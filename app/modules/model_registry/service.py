"""Model registry service managing registered weights, adapters, and capabilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.annotation_types import TaskType
from app.core.exceptions import ModelError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import ModelRecord
from app.database.repositories import ModelRepository
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID
from app.modules.model_adapters.base import AdapterType
from app.modules.model_adapters.factory import ModelAdapterFactory, inspect_weights_file

logger = get_logger("modules.model_registry")


class ModelRegistry:
    """Registers external/local model weights without copying or modifying original weight files."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.repo = ModelRepository(db)

    def register_model(
        self,
        name: str,
        weights_path: Path | str,
        adapter_type: str | None = None,
        task_type: str | None = None,
        config: dict[str, Any] | None = None,
        notes: str = "",
        probe_capabilities: bool = True,
    ) -> ModelRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ModelError("Model name is required.")

        merged_cfg = dict(config or {})
        is_api = adapter_type in {AdapterType.GPT_VISION.value, AdapterType.GEMINI_VISION.value} or str(weights_path).startswith("api://")
        if is_api:
            eff_adapter = adapter_type or (
                AdapterType.GEMINI_VISION.value if "gemini" in str(weights_path).lower() else AdapterType.GPT_VISION.value
            )
            eff_task = task_type or TaskType.DETECTION.value
            default_mid = DEFAULT_GEMINI_MODEL_ID if eff_adapter == AdapterType.GEMINI_VISION.value else DEFAULT_GPT_MODEL_ID
            api_model_id = str(merged_cfg.get("model_id") or default_mid).strip()
            merged_cfg.setdefault("model_id", api_model_id)
            prefix = "gemini" if eff_adapter == AdapterType.GEMINI_VISION.value else "openai"
            weights_str = str(weights_path) if str(weights_path).startswith("api://") else f"api://{prefix}/{api_model_id}"
            caps = {
                "supported_tasks": [TaskType.DETECTION.value],
                "class_names": merged_cfg.get("class_names", {}),
                "supports_prompts": True,
                "supports_batch": True,
                "input_size": None,
                "framework": "google-genai" if eff_adapter == AdapterType.GEMINI_VISION.value else "openai-responses",
                "device": "api",
            }
            record = ModelRecord(
                name=clean_name,
                adapter_type=eff_adapter,
                task_type=eff_task,
                weights_path=weights_str,
                config=merged_cfg,
                capabilities=caps,
                is_available=True,
                notes=notes.strip(),
            )
            created = self.repo.create(record)
            logger.info("Registered API provider '%s' (%s / %s)", created.name, created.adapter_type, created.task_type)
            return created

        path = Path(weights_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise ModelError(f"Model weights file does not exist: {path}")

        probed = inspect_weights_file(path) if probe_capabilities else {}
        eff_adapter = adapter_type or str(probed.get("adapter_type", ""))
        if not eff_adapter:
            raise ModelError("Adapter type must be specified.")
        if eff_adapter not in ModelAdapterFactory.supported_types():
            raise ModelError(f"Unsupported adapter type '{eff_adapter}'.")

        eff_task = task_type or str(probed.get("task_type", TaskType.DETECTION.value))
        if "class_names" not in merged_cfg and probed.get("class_names"):
            merged_cfg["class_names"] = probed["class_names"]
        if "input_size" not in merged_cfg and probed.get("input_size"):
            merged_cfg["input_size"] = probed["input_size"]

        caps = {
            "supported_tasks": [eff_task],
            "class_names": merged_cfg.get("class_names", {}),
            "input_size": merged_cfg.get("input_size"),
        }

        record = ModelRecord(
            name=clean_name,
            adapter_type=eff_adapter,
            task_type=eff_task,
            weights_path=str(path),
            config=merged_cfg,
            capabilities=caps,
            is_available=True,
            notes=notes.strip(),
        )
        created = self.repo.create(record)
        logger.info("Registered model '%s' (%s / %s)", created.name, created.adapter_type, created.task_type)
        return created

    def register_gpt_vision_provider(
        self,
        name: str = "GPT Vision (OpenAI)",
        model_id: str = DEFAULT_GPT_MODEL_ID,
        config: dict[str, Any] | None = None,
        notes: str = "OpenAI Responses API vision object detection provider",
    ) -> ModelRecord:
        """Ensure an OpenAI GPT Vision provider entry exists in the model registry."""
        for existing in self.repo.list_all():
            if existing.adapter_type == AdapterType.GPT_VISION.value:
                if model_id and existing.config.get("model_id") != model_id:
                    existing.config["model_id"] = model_id
                    existing.weights_path = f"api://openai/{model_id}"
                    self.repo.update(existing)
                return existing
        merged = dict(config or {})
        merged.setdefault("model_id", model_id)
        return self.register_model(
            name=name,
            weights_path=f"api://openai/{model_id}",
            adapter_type=AdapterType.GPT_VISION.value,
            task_type=TaskType.DETECTION.value,
            config=merged,
            notes=notes,
            probe_capabilities=False,
        )

    def register_gemini_vision_provider(
        self,
        name: str = "Gemini Vision (Google)",
        model_id: str = DEFAULT_GEMINI_MODEL_ID,
        config: dict[str, Any] | None = None,
        notes: str = "Google Gemini API vision object detection provider",
    ) -> ModelRecord:
        """Ensure a Google Gemini Vision provider entry exists in the model registry."""
        for existing in self.repo.list_all():
            if existing.adapter_type == AdapterType.GEMINI_VISION.value:
                if model_id and existing.config.get("model_id") != model_id:
                    existing.config["model_id"] = model_id
                    existing.weights_path = f"api://gemini/{model_id}"
                    self.repo.update(existing)
                return existing
        merged = dict(config or {})
        merged.setdefault("model_id", model_id)
        return self.register_model(
            name=name,
            weights_path=f"api://gemini/{model_id}",
            adapter_type=AdapterType.GEMINI_VISION.value,
            task_type=TaskType.DETECTION.value,
            config=merged,
            notes=notes,
            probe_capabilities=False,
        )

    def discover_local_models(self, models_dir: Path) -> list[ModelRecord]:
        """Non-destructively register existing local model weights found in `models_dir`."""
        if not models_dir.exists() or not models_dir.is_dir():
            return []
        existing_paths = {
            str(Path(m.weights_path).expanduser().resolve())
            for m in self.repo.list_all()
            if not str(m.weights_path).startswith("api://")
        }
        registered: list[ModelRecord] = []
        for weight_file in sorted(models_dir.iterdir()):
            if not weight_file.is_file() or weight_file.suffix.lower() not in {".pt", ".pth", ".onnx"}:
                continue
            resolved = str(weight_file.resolve())
            if resolved in existing_paths:
                continue
            try:
                rec = self.register_model(
                    name=weight_file.stem,
                    weights_path=weight_file,
                    probe_capabilities=True,
                )
                registered.append(rec)
                existing_paths.add(resolved)
            except Exception as exc:
                logger.warning("Skipping auto-discovery for '%s': %s", weight_file.name, exc)
        return registered

    def list_models(self, task_type: str | None = None) -> list[ModelRecord]:
        models = self.repo.list_all()
        for m in models:
            if m.adapter_type in {AdapterType.GPT_VISION.value, AdapterType.GEMINI_VISION.value} or str(m.weights_path).startswith("api://"):
                exists = True
            else:
                exists = Path(m.weights_path).exists()
            if exists != m.is_available:
                m.is_available = exists
                self.repo.update(m)
        if task_type:
            models = [m for m in models if m.task_type == task_type]
        return models

    def get_model(self, model_id: str) -> ModelRecord:
        model = self.repo.get(model_id)
        if model is None:
            raise ModelError(f"Model '{model_id}' not found in registry.")
        return model

    def update_model(self, model: ModelRecord) -> ModelRecord:
        return self.repo.update(model)

    def delete_model(self, model_id: str) -> None:
        self.repo.delete(model_id)
