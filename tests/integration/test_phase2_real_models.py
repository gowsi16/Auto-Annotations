"""Integration tests running real YOLO Detection, YOLO Segmentation, and ONNX models."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.annotation_types import ReviewStatus, TaskType
from app.core.context import AppContext
from app.core.exceptions import ModelCompatibilityError
from app.modules.model_adapters.base import AdapterType
from app.ui.main_window import MainWindow

WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "model-weights"
FRAMES_DIR = Path(__file__).resolve().parents[3] / "HL_Mando-Dataset" / "Extracted_Frames"


def _sample_bgr(tmp_path: Path) -> np.ndarray:
    real_frame = FRAMES_DIR / "frame_00001.jpg"
    if real_frame.exists():
        img = cv2.imread(str(real_frame))
        if img is not None:
            return img
    arr = np.full((640, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(arr, (120, 140), (420, 440), (30, 210, 80), -1)
    return arr


def test_real_yolo_detection_and_compatibility_guard(app_ctx: AppContext, tmp_path: Path) -> None:
    det_weights = WEIGHTS_DIR / "packet_cut_detect_3class_yolov8n_960.pt"
    if not det_weights.exists():
        pytest.skip(f"Local detection weights not found: {det_weights}")

    rec = app_ctx.model_registry.register_model(
        name="Real YOLOv8n Det",
        weights_path=det_weights,
    )
    assert rec.adapter_type == AdapterType.YOLO_DETECTION.value
    assert rec.task_type == TaskType.DETECTION.value

    bgr = _sample_bgr(tmp_path)
    preds = app_ctx.inference_engine.predict_image_array(
        model_id=rec.id,
        image_bgr=bgr,
        image_id="frame_1",
        expected_task=TaskType.DETECTION,
        conf=0.10,
    )
    assert isinstance(preds, list)
    for p in preds:
        assert p.review_status == ReviewStatus.AI_GENERATED
        assert p.bbox is not None and len(p.bbox) == 4

    with pytest.raises(ModelCompatibilityError):
        app_ctx.inference_engine.predict_image_array(
            model_id=rec.id,
            image_bgr=bgr,
            image_id="frame_1",
            expected_task=TaskType.SEGMENTATION,
        )

    app_ctx.inference_engine.unload_all()


def test_real_yolo_segmentation_adapter(app_ctx: AppContext, tmp_path: Path) -> None:
    seg_weights = WEIGHTS_DIR / "packet_cut_seg_2class_yolo11n_960.pt"
    if not seg_weights.exists():
        pytest.skip(f"Local segmentation weights not found: {seg_weights}")

    rec = app_ctx.model_registry.register_model(
        name="Real YOLO11n Seg",
        weights_path=seg_weights,
    )
    assert rec.adapter_type == AdapterType.YOLO_SEGMENTATION.value
    assert rec.task_type == TaskType.SEGMENTATION.value

    bgr = _sample_bgr(tmp_path)
    preds = app_ctx.inference_engine.predict_image_array(
        model_id=rec.id,
        image_bgr=bgr,
        image_id="frame_seg",
        expected_task=TaskType.SEGMENTATION,
        conf=0.05,
    )
    assert isinstance(preds, list)
    for p in preds:
        assert p.task_type == TaskType.SEGMENTATION
        assert p.review_status == ReviewStatus.AI_GENERATED
        assert p.bbox is not None
    app_ctx.inference_engine.unload_all()


def test_real_onnx_models_and_models_page_ui(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    onnx_seg = WEIGHTS_DIR / "hand_seg_yolo26s_320.onnx"
    onnx_cls = WEIGHTS_DIR / "bag_fp_filter_resnet18_224.onnx"
    onnx_det = WEIGHTS_DIR / "PenDrive-Copy" / "jewel_acid_detection.onnx"

    bgr = _sample_bgr(tmp_path)

    if onnx_seg.exists():
        m_seg = app_ctx.model_registry.register_model("Real ONNX Hand Seg", onnx_seg)
        assert m_seg.adapter_type == AdapterType.ONNX.value
        assert m_seg.task_type == TaskType.SEGMENTATION.value
        preds = app_ctx.inference_engine.predict_image_array(
            m_seg.id, bgr, "img_seg", expected_task=TaskType.SEGMENTATION, conf=0.10
        )
        assert isinstance(preds, list)

    if onnx_cls.exists():
        m_cls = app_ctx.model_registry.register_model(
            "Real ONNX ResNet18 Cls",
            onnx_cls,
            adapter_type=AdapterType.ONNX.value,
            task_type=TaskType.CLASSIFICATION.value,
            config={"class_names": {0: "bg", 1: "bag"}, "input_size": [224, 224]},
        )
        preds = app_ctx.inference_engine.predict_image_array(
            m_cls.id, bgr, "img_cls", expected_task=TaskType.CLASSIFICATION
        )
        assert len(preds) == 1
        assert 0.0 <= (preds[0].confidence or 0.0) <= 1.0

    if onnx_det.exists():
        m_det = app_ctx.model_registry.register_model("Real ONNX Det", onnx_det)
        preds = app_ctx.inference_engine.predict_image_array(
            m_det.id, bgr, "img_det", conf=0.10
        )
        assert isinstance(preds, list)

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("models")
    models_page = win._pages["models"]
    assert models_page.models_table.rowCount() >= 1
    models_page._unload_active()
    assert app_ctx.inference_engine.active_model_info() is None
    win.close()
