"""Single-active-model InferenceEngine with compatibility checks and RAM cleanup."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from app.core.annotation_types import NormalizedAnnotation, TaskType
from app.core.config import AppConfig
from app.core.exceptions import InferenceError, JobCancelledError, ModelError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import ImageRecord, ModelRecord
from app.modules.model_adapters.base import AdapterType, BaseModelAdapter
from app.modules.model_adapters.factory import ModelAdapterFactory
from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
from app.modules.gemini_vision.gemini_settings import GeminiSettingsManager
from app.modules.gpt_vision.gpt_api_client import GptApiClient, TokenUsageSummary
from app.modules.gpt_vision.gpt_settings import GptSettingsManager
from app.modules.model_registry.service import ModelRegistry
from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
from app.modules.ollama_vision.ollama_settings import OllamaSettingsManager
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import CancellationToken

logger = get_logger("modules.inference_engine")


class InferenceEngine:
    """Executes AI inference through universal adapters while capping RAM footprint."""

    def __init__(
        self,
        db: DatabaseManager,
        app_config: AppConfig,
        model_registry: ModelRegistry,
        gpt_settings_manager: GptSettingsManager | None = None,
        gpt_api_client: GptApiClient | None = None,
        gemini_settings_manager: GeminiSettingsManager | None = None,
        gemini_api_client: GeminiApiClient | None = None,
        ollama_settings_manager: OllamaSettingsManager | None = None,
        ollama_api_client: OllamaApiClient | None = None,
    ) -> None:
        self.db = db
        self.app_config = app_config
        self.registry = model_registry
        self.gpt_settings_manager = gpt_settings_manager
        self.gpt_api_client = gpt_api_client
        self.gemini_settings_manager = gemini_settings_manager
        self.gemini_api_client = gemini_api_client
        self.ollama_settings_manager = ollama_settings_manager
        self.ollama_api_client = ollama_api_client
        self._lock = threading.RLock()
        self._active_model_id: str | None = None
        self._active_model_record: ModelRecord | None = None
        self._active_adapter: BaseModelAdapter | None = None

    def load_model(self, model_id: str, runtime_config: dict[str, Any] | None = None) -> BaseModelAdapter:
        """Load the requested model, unloading any different active model first."""
        with self._lock:
            record = self.registry.get_model(model_id)
            if self._active_model_id == model_id and self._active_adapter is not None and self._active_adapter.is_loaded:
                if runtime_config:
                    self._active_adapter.configure(runtime_config)
                return self._active_adapter

            self.unload_all()

            merged_cfg = dict(record.config)
            merged_cfg.setdefault("device", self.app_config.default_device)
            merged_cfg.setdefault("task_type", record.task_type)
            if record.adapter_type == AdapterType.OLLAMA_VISION:
                if self.ollama_settings_manager is not None:
                    merged_cfg.setdefault("settings_manager", self.ollama_settings_manager)
                if self.ollama_api_client is not None:
                    merged_cfg.setdefault("api_client", self.ollama_api_client)
            if runtime_config:
                merged_cfg.update(runtime_config)

            weights_arg = (
                Path(record.weights_path)
                if not str(record.weights_path).startswith("api://")
                else Path(record.weights_path)
            )
            adapter = ModelAdapterFactory.create(
                adapter_type=record.adapter_type,
                weights_path=weights_arg,
                config=merged_cfg,
            )
            adapter.load()

            # Persist refreshed capabilities from live loaded model
            caps = adapter.capabilities()
            record.capabilities = caps.to_dict()
            record.is_available = True
            self.registry.update_model(record)

            self._active_model_id = model_id
            self._active_model_record = record
            self._active_adapter = adapter
            return adapter

    def active_model_info(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_adapter is None or self._active_model_record is None:
                return None
            return {
                "model_id": self._active_model_id,
                "name": self._active_model_record.name,
                "adapter_type": self._active_model_record.adapter_type,
                "task_type": self._active_model_record.task_type,
                "loaded": self._active_adapter.is_loaded,
                "device": self._active_adapter.capabilities().device,
            }

    def unload_all(self) -> None:
        """Unload currently loaded primary adapter and trigger garbage collection."""
        with self._lock:
            if self._active_adapter is not None:
                try:
                    self._active_adapter.unload()
                except Exception as exc:
                    logger.warning("Error unloading adapter: %s", exc)
            self._active_adapter = None
            self._active_model_id = None
            self._active_model_record = None

    def consume_last_gpt_usage(self) -> tuple[TokenUsageSummary | None, str | None]:
        """Return and clear the most recent GPT single-image token summary and error."""
        with self._lock:
            if self._active_adapter is not None and hasattr(self._active_adapter, "consume_last_usage"):
                return self._active_adapter.consume_last_usage()  # type: ignore[no-any-return]
            return None, None

    def predict_image_array(
        self,
        model_id: str,
        image_bgr: np.ndarray,
        image_id: str,
        expected_task: TaskType | None = None,
        conf: float | None = None,
        iou: float | None = None,
        runtime_config: dict[str, Any] | None = None,
        class_names: list[str] | None = None,
        token: CancellationToken | None = None,
    ) -> list[NormalizedAnnotation]:
        """Run inference on an in-memory BGR image and return NormalizedAnnotations."""
        with self._lock:
            adapter = self.load_model(model_id, runtime_config=runtime_config)
            record = self._active_model_record
            assert record is not None

            if expected_task is not None:
                adapter.validate_compatibility(expected_task)

            kwargs: dict[str, Any] = {}
            if conf is not None:
                kwargs["conf"] = conf
            if iou is not None:
                kwargs["iou"] = iou
            vision_adapters = {AdapterType.OLLAMA_VISION}
            if adapter.adapter_type in vision_adapters:
                if class_names is not None:
                    kwargs["class_names"] = class_names
                if token is not None:
                    kwargs["token"] = token

            raw_preds = adapter.predict(image_bgr, **kwargs)
            overrides = record.config.get("class_mapping", {})
            eff_source = record.name
            if adapter.adapter_type in vision_adapters and raw_preds:
                eff_source = str(raw_preds[0].metadata.get("model_source") or record.name)
            return adapter.normalize_output(
                raw_preds,
                image_id=image_id,
                model_source=eff_source,
                class_name_overrides=overrides,
            )

    def predict_image_record(
        self,
        model_id: str,
        image_rec: ImageRecord,
        expected_task: TaskType | None = None,
        conf: float | None = None,
        iou: float | None = None,
        runtime_config: dict[str, Any] | None = None,
        class_names: list[str] | None = None,
        token: CancellationToken | None = None,
    ) -> list[NormalizedAnnotation]:
        """Load image from disk safely and run inference."""
        if image_rec.is_corrupt:
            raise InferenceError(f"Cannot run inference on corrupt image '{image_rec.file_name}'.")
        bgr = load_image_bgr(Path(image_rec.file_path))
        if bgr is None:
            raise InferenceError(f"Failed to decode image file: {image_rec.file_path}")
        return self.predict_image_array(
            model_id=model_id,
            image_bgr=bgr,
            image_id=image_rec.id,
            expected_task=expected_task,
            conf=conf,
            iou=iou,
            runtime_config=runtime_config,
            class_names=class_names,
            token=token,
        )

    def predict_batch_records(
        self,
        model_id: str,
        image_records: list[ImageRecord],
        expected_task: TaskType | None = None,
        conf: float | None = None,
        iou: float | None = None,
        runtime_config: dict[str, Any] | None = None,
        class_names: list[str] | None = None,
        token: CancellationToken | None = None,
    ) -> dict[str, tuple[list[NormalizedAnnotation] | None, str | None]]:
        """Run inference over a batch of ImageRecords, returning {image_id: (annotations, error)}."""
        results: dict[str, tuple[list[NormalizedAnnotation] | None, str | None]] = {}
        with self._lock:
            adapter = self.load_model(model_id, runtime_config=runtime_config)
            record = self._active_model_record
            assert record is not None
            if expected_task is not None:
                adapter.validate_compatibility(expected_task)

            valid_items: list[tuple[ImageRecord, np.ndarray]] = []
            for rec in image_records:
                if rec.is_corrupt:
                    results[rec.id] = (None, rec.error_message or "Corrupt image")
                    continue
                bgr = load_image_bgr(Path(rec.file_path))
                if bgr is None:
                    results[rec.id] = (None, f"Failed decoding image: {rec.file_path}")
                    continue
                valid_items.append((rec, bgr))

            if not valid_items:
                return results

            kwargs: dict[str, Any] = {}
            if conf is not None:
                kwargs["conf"] = conf
            if iou is not None:
                kwargs["iou"] = iou
            overrides = record.config.get("class_mapping", {})

            if adapter.adapter_type == AdapterType.OLLAMA_VISION:
                if class_names is not None:
                    kwargs["class_names"] = class_names
                if token is not None:
                    kwargs["token"] = token
                for rec, img in valid_items:
                    if token is not None:
                        token.check_point()
                    try:
                        raw_preds = adapter.predict(img, **kwargs)
                        eff_source = str(raw_preds[0].metadata.get("model_source")) if raw_preds else record.name
                        norm = adapter.normalize_output(
                            raw_preds,
                            image_id=rec.id,
                            model_source=eff_source,
                            class_name_overrides=overrides,
                        )
                        results[rec.id] = (norm, None)
                    except JobCancelledError:
                        raise
                    except Exception as exc:
                        results[rec.id] = (None, str(exc))
                return results

            raw_batch = adapter.predict_batch([img for _, img in valid_items], **kwargs)
            for (rec, _img), raw_preds in zip(valid_items, raw_batch):
                norm = adapter.normalize_output(
                    raw_preds,
                    image_id=rec.id,
                    model_source=record.name,
                    class_name_overrides=overrides,
                )
                results[rec.id] = (norm, None)

            return results
