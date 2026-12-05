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
from app.modules.model_adapters.base import AdapterType
from app.modules.model_adapters.factory import ModelAdapterFactory, inspect_weights_file
from app.modules.ollama_vision.ollama_settings import DEFAULT_OLLAMA_MODEL_ID

logger = get_logger("modules.model_registry")

_API_PROVIDER_SPECS: dict[str, tuple[str, str, str, str]] = {
    AdapterType.OLLAMA_VISION.value: ("ollama", DEFAULT_OLLAMA_MODEL_ID, "ollama-http", "local"),
}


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
        is_api = adapter_type in _API_PROVIDER_SPECS or str(weights_path).startswith("api://")
        if is_api:
            eff_adapter = adapter_type or AdapterType.OLLAMA_VISION.value
            prefix, default_mid, framework, device = _API_PROVIDER_SPECS[AdapterType.OLLAMA_VISION.value]
            if eff_adapter != AdapterType.OLLAMA_VISION.value or (
                str(weights_path).startswith("api://") and not str(weights_path).startswith("api://ollama/")
            ):
                raise ModelError("Only the local Qwen vision provider is supported.")
            eff_task = task_type or TaskType.DETECTION.value
            api_model_id = str(merged_cfg.get("model_id") or default_mid).strip()
            merged_cfg.setdefault("model_id", api_model_id)
            weights_str = str(weights_path) if str(weights_path).startswith("api://") else f"api://{prefix}/{api_model_id}"
            caps = {
                "supported_tasks": [TaskType.DETECTION.value],
                "class_names": merged_cfg.get("class_names", {}),
                "supports_prompts": True,
                "supports_batch": True,
                "input_size": None,
                "framework": framework,
                "device": device,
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

    def _ensure_api_vision_provider(
        self,
        *,
        adapter_type: str,
        name: str,
        model_id: str,
        config: dict[str, Any] | None,
        notes: str,
    ) -> ModelRecord:
        prefix, _def_mid, _fw, _dev = _API_PROVIDER_SPECS[adapter_type]
        for existing in self.repo.list_all():
            if existing.adapter_type == adapter_type:
                if model_id and existing.config.get("model_id") != model_id:
                    existing.config["model_id"] = model_id
                    existing.weights_path = f"api://{prefix}/{model_id}"
                    self.repo.update(existing)
                return existing
        merged = dict(config or {})
        merged.setdefault("model_id", model_id)
        return self.register_model(
            name=name,
            weights_path=f"api://{prefix}/{model_id}",
            adapter_type=adapter_type,
            task_type=TaskType.DETECTION.value,
            config=merged,
            notes=notes,
            probe_capabilities=False,
        )

    def register_ollama_vision_provider(
        self,
        name: str = "Local Qwen Vision",
        model_id: str = DEFAULT_OLLAMA_MODEL_ID,
        config: dict[str, Any] | None = None,
        notes: str = "Local Ollama vision-language object detection provider",
    ) -> ModelRecord:
        """Ensure a Local Ollama Vision provider entry exists in the model registry."""
        return self._ensure_api_vision_provider(
            adapter_type=AdapterType.OLLAMA_VISION.value,
            name=name,
            model_id=model_id,
            config=config,
            notes=notes,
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
        models = [
            model for model in self.repo.list_all()
            if model.adapter_type not in {AdapterType.GPT_VISION.value, AdapterType.GEMINI_VISION.value}
        ]
        for m in models:
            if m.adapter_type in _API_PROVIDER_SPECS or str(m.weights_path).startswith("api://"):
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
