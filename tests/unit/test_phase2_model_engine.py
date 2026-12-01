"""Unit tests for Phase 2 Model Registry, Adapters, Compatibility Validation, and Memory Unloading."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

from app.core.annotation_types import ReviewStatus, TaskType
from app.core.context import AppContext
from app.core.exceptions import ModelCompatibilityError, ModelError
from app.modules.model_adapters.base import AdapterType
from tests.conftest import make_synthetic_image


class _TinyTorchScriptClassifier(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Deterministic 2-class logits based on image mean
        m = x.mean(dim=(1, 2, 3), keepdim=False)
        return torch.stack([m * 2.0, 1.0 - m], dim=1)


class _TinyTorchScriptDetector(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        # Always emit one deterministic detection box inside [10, 15, 90, 85]
        return [
            {
                "boxes": torch.tensor([[10.0, 15.0, 90.0, 85.0]], dtype=torch.float32),
                "scores": torch.tensor([0.91], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.int64),
            }
        ]


def test_custom_pytorch_torchscript_adapters_and_memory_unload(app_ctx: AppContext, tmp_path: Path) -> None:
    cls_path = tmp_path / "tiny_cls.pt"
    det_path = tmp_path / "tiny_det.pt"
    torch.jit.script(_TinyTorchScriptClassifier()).save(str(cls_path))
    torch.jit.script(_TinyTorchScriptDetector()).save(str(det_path))

    m_cls = app_ctx.model_registry.register_model(
        name="Tiny TorchScript Classifier",
        weights_path=cls_path,
        adapter_type=AdapterType.CUSTOM_PYTORCH.value,
        task_type=TaskType.CLASSIFICATION.value,
        config={"class_names": {0: "normal", 1: "anomaly"}, "input_size": [64, 64]},
        probe_capabilities=False,
    )
    m_det = app_ctx.model_registry.register_model(
        name="Tiny TorchScript Detector",
        weights_path=det_path,
        adapter_type=AdapterType.CUSTOM_PYTORCH.value,
        task_type=TaskType.DETECTION.value,
        config={
            "class_names": {1: "component"},
            "input_size": [128, 128],
            "output_mode": "torchvision_detector",
        },
        probe_capabilities=False,
    )

    img_path = make_synthetic_image(tmp_path / "sample.jpg", 128, 128)
    import cv2

    bgr = cv2.imread(str(img_path))
    assert bgr is not None

    # Run classifier
    cls_preds = app_ctx.inference_engine.predict_image_array(
        model_id=m_cls.id,
        image_bgr=bgr,
        image_id="img-1",
        expected_task=TaskType.CLASSIFICATION,
    )
    assert len(cls_preds) == 1
    assert cls_preds[0].class_name in {"normal", "anomaly"}
    assert cls_preds[0].review_status == ReviewStatus.AI_GENERATED
    assert app_ctx.inference_engine.active_model_info()["model_id"] == m_cls.id

    # Compatibility check rejects classification model for segmentation task
    with pytest.raises(ModelCompatibilityError):
        app_ctx.inference_engine.predict_image_array(
            model_id=m_cls.id,
            image_bgr=bgr,
            image_id="img-1",
            expected_task=TaskType.SEGMENTATION,
        )

    # Loading detector automatically unloads classifier (single-active-model guard)
    det_preds = app_ctx.inference_engine.predict_image_array(
        model_id=m_det.id,
        image_bgr=bgr,
        image_id="img-1",
        expected_task=TaskType.DETECTION,
    )
    assert len(det_preds) == 1
    assert det_preds[0].class_name == "component"
    assert det_preds[0].bbox == [10.0, 15.0, 90.0, 85.0]
    assert det_preds[0].confidence == pytest.approx(0.91, abs=1e-3)
    assert app_ctx.inference_engine.active_model_info()["model_id"] == m_det.id

    app_ctx.inference_engine.unload_all()
    assert app_ctx.inference_engine.active_model_info() is None


def test_model_registry_validation(app_ctx: AppContext, tmp_path: Path) -> None:
    with pytest.raises(ModelError):
        app_ctx.model_registry.register_model(
            name="Missing",
            weights_path=tmp_path / "missing.pt",
            adapter_type=AdapterType.YOLO_DETECTION.value,
        )
