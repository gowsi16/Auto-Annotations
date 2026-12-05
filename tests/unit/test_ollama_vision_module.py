"""Unit & UI integration tests for Local Ollama Vision integration (offline mocked HTTP + AppContext)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from app.core.annotation_types import (
    CombinedPredictionMode,
    DatasetRole,
    ProviderType,
    ReviewStatus,
    TaskType,
)
from app.core.context import AppContext
from app.core.exceptions import ConfigurationError, InferenceError
from app.modules.gpt_vision.gpt_prediction_schema import (
    GptBox2D,
    GptDetectedObject,
    GptImagePredictionResponse,
)
from app.modules.gpt_vision.gpt_reference_analyzer import ReferenceAnalysisResponse, ReferenceClassKnowledge
from app.modules.gpt_vision.gpt_reference_predictor import (
    RefDetectedObject,
    RefTargetDetectionResponse,
)
from app.modules.model_adapters.base import AdapterType, RawPrediction
from app.modules.model_adapters.factory import ModelAdapterFactory
from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
from app.modules.ollama_vision.ollama_settings import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL_ID,
    build_ollama_model_choices,
    normalize_ollama_base_url,
)
from app.ui.main_window import MainWindow


def test_ollama_settings_validation_and_choices(app_ctx: AppContext) -> None:
    assert normalize_ollama_base_url("http://127.0.0.1:11434/") == DEFAULT_OLLAMA_BASE_URL
    with pytest.raises(ConfigurationError):
        normalize_ollama_base_url("ftp://invalid-endpoint")

    choices = build_ollama_model_choices("qwen3-vl:4b", ["custom-vl:latest", "qwen3-vl:2b"])
    assert choices[0] == "qwen3-vl:4b"
    assert "custom-vl:latest" in choices
    assert DEFAULT_OLLAMA_MODEL_ID in choices

    cfg = app_ctx.ollama_settings_manager.load()
    assert cfg.base_url == DEFAULT_OLLAMA_BASE_URL
    assert cfg.model_id == DEFAULT_OLLAMA_MODEL_ID


def test_ollama_client_adapter_and_registry(app_ctx: AppContext) -> None:
    assert AdapterType.OLLAMA_VISION.value in ModelAdapterFactory.supported_types()

    parsed_qwen_1000 = GptImagePredictionResponse(
        objects=[
            GptDetectedObject(
                class_name="part",
                bbox=GptBox2D(x_min=100.0, y_min=200.0, x_max=600.0, y_max=800.0),
                model_estimated_confidence=0.88,
                uncertainty_level="low",
                description="Local Qwen3-VL detected part",
            )
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5vl:3b"}, {"name": "qwen3-vl:2b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] in {"qwen2.5vl:3b", "qwen3-vl:2b"}
            if body["model"] == "qwen3-vl:2b":
                assert body.get("think") is False
                assert body["messages"][-1]["role"] == "assistant"
                assert "</think>" in body["messages"][-1]["content"]
            else:
                assert "think" not in body
                assert body["messages"][-1]["role"] == "user"
            if body.get("format"):
                assert body["options"]["num_ctx"] >= 5352 + body["options"]["num_predict"]
                content = parsed_qwen_1000.model_dump_json()
            else:
                content = "OK"
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 110,
                    "eval_count": 25,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client = OllamaApiClient(http_client_factory=lambda t: httpx.Client(transport=transport, timeout=t))

    models = client.list_models(DEFAULT_OLLAMA_BASE_URL)
    assert models == ["qwen2.5vl:3b", "qwen3-vl:2b"]

    conn = client.test_connection(DEFAULT_OLLAMA_BASE_URL, "qwen2.5vl:3b")
    assert conn.ok is True
    assert conn.status == "connected"
    assert conn.usage.total_tokens == 135

    conn_q3 = client.test_connection(DEFAULT_OLLAMA_BASE_URL, "qwen3-vl:2b")
    assert conn_q3.ok is True
    assert conn_q3.status == "connected"

    missing_conn = client.test_connection(DEFAULT_OLLAMA_BASE_URL, "qwen3-vl:8b")
    assert missing_conn.ok is False
    assert "ollama pull qwen3-vl:8b" in missing_conn.message

    app_ctx.inference_engine.ollama_api_client = client
    rec = app_ctx.model_registry.register_ollama_vision_provider()
    assert rec.adapter_type == AdapterType.OLLAMA_VISION.value
    assert rec.is_available is True

    img = np.full((200, 300, 3), 90, dtype=np.uint8)
    anns = app_ctx.inference_engine.predict_image_array(
        model_id=rec.id,
        image_bgr=img,
        image_id="img_ol_1",
        expected_task=TaskType.DETECTION,
        class_names=["part"],
    )
    assert len(anns) == 1
    assert anns[0].class_name == "part"
    assert anns[0].provider_type == ProviderType.OLLAMA.value
    assert anns[0].bbox == [30.0, 40.0, 180.0, 160.0]


def test_ollama_combined_reference_and_ui_workflow(qtbot, app_ctx: AppContext, tmp_path: Path, monkeypatch) -> None:
    proj = app_ctx.project_manager.create_project("Ollama Flow", TaskType.SEGMENTATION.value)
    app_ctx.class_manager.add_class(proj.id, "part")

    ref_root = tmp_path / "ref_yolo"
    (ref_root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (ref_root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (ref_root / "data.yaml").write_text("names:\n  0: part\n", encoding="utf-8")
    cv2.imwrite(str(ref_root / "images" / "train" / "r1.jpg"), np.full((240, 320, 3), 120, dtype=np.uint8))
    (ref_root / "labels" / "train" / "r1.txt").write_text("0 0.40 0.45 0.35 0.50\n", encoding="utf-8")
    ref_sum = app_ctx.dataset_manager.import_yolo_dataset(
        proj.id, ref_root, dataset_name="RefDS", role=DatasetRole.REFERENCE.value
    )

    tgt_dir = tmp_path / "tgt"
    tgt_dir.mkdir()
    t_img_arr = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(t_img_arr, (60, 50), (200, 180), (240, 240, 240), -1)
    cv2.imwrite(str(tgt_dir / "t1.jpg"), t_img_arr)
    tgt_sum = app_ctx.dataset_manager.import_images(
        proj.id, [tgt_dir], dataset_name="TgtDS", role=DatasetRole.TARGET.value
    )

    sam2_path = Path(__file__).resolve().parents[2] / "models" / "sam2.1_hiera_tiny.pt"
    sam_rec = app_ctx.model_registry.register_model(
        name="sam2_test",
        weights_path=sam2_path,
        adapter_type=AdapterType.SAM2.value,
        task_type=TaskType.SEGMENTATION.value,
        probe_capabilities=False,
    )

    ref_resp = ReferenceAnalysisResponse(
        global_visual_summary="White rectangular parts on dark background",
        class_profiles=[
            ReferenceClassKnowledge(
                class_name="part",
                appearance="Bright rectangular part",
                shape_and_structure="Rectangular solid",
                class_differences="Distinct bright white rectangle",
                annotation_boundaries="Tight bbox around edges",
                similarity_cues="Solid bright white interior",
            )
        ],
    )
    tgt_resp = RefTargetDetectionResponse(
        objects=[
            RefDetectedObject(
                class_name="part",
                bbox=[60.0, 50.0, 200.0, 180.0],
                confidence=0.92,
                uncertainty="low",
                reason="Matches reference class part",
            )
        ]
    )

    class _FakeOllamaClient:
        def generate_structured(self, *, schema_cls, **_kw):
            from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary

            if schema_cls.__name__ == "ReferenceAnalysisResponse":
                return ref_resp, TokenUsageSummary(100, 30, 130)
            return schema_cls(additional_objects=tgt_resp.objects), TokenUsageSummary(90, 20, 110)

    fake_client = _FakeOllamaClient()
    app_ctx.combined_predictor.analyzer.ollama_client = fake_client
    app_ctx.combined_predictor.predictor.ollama_client = fake_client

    fake_yolo = SimpleNamespace(predict_batch=lambda images, **kwargs: [
        [RawPrediction(class_name="part", class_id=0, bbox=[60, 50, 200, 180], confidence=0.92)]
        for _ in images
    ])
    monkeypatch.setattr(app_ctx.inference_engine, "load_model", lambda _id: fake_yolo)

    summary = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=tgt_sum.dataset.id,
        reference_dataset_id=ref_sum.dataset.id,
        mode=CombinedPredictionMode.GPT_YOLO_SAM.value,
        yolo_model_id="test-yolo",
        sam_model_id=sam_rec.id,
        gpt_model_id="qwen2.5vl:3b",
        vision_provider="ollama",
    )
    assert summary.processed_images == 1
    assert summary.annotations_created >= 1
    tgt_im = app_ctx.dataset_manager.list_images(tgt_sum.dataset.id)[0]
    anns = app_ctx.review_engine.get_image_annotations(tgt_im.id)
    assert anns and anns[0].provider_type == ProviderType.OLLAMA_YOLO_SAM.value
    assert anns[0].review_status == ReviewStatus.PENDING_REVIEW.value

    local = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=tgt_sum.dataset.id,
        mode=CombinedPredictionMode.YOLO_SAM.value,
        yolo_model_id="test-yolo",
        sam_model_id=sam_rec.id,
    )
    assert local.processed_images == 1
    assert local.annotations_created >= 1
    assert local.gpt_api_calls == 0

    # UI checks across Settings, Auto Annotate, and Reference Prediction
    app_ctx.set_active_project(proj.id)
    app_ctx.model_registry.register_ollama_vision_provider()
    win = MainWindow(app_ctx)
    qtbot.addWidget(win)

    win.navigate_to("auto_annotate")
    aa = win._pages["auto_annotate"]
    idx = aa.method_combo.findData("ollama_yolo_sam")
    assert idx >= 0
    aa.method_combo.setCurrentIndex(idx)
    assert aa.vision_model_combo.currentText() == "qwen2.5vl:3b"

    win.navigate_to("ref_predict")
    rp = win._pages["ref_predict"]
    assert [rp.mode_combo.itemText(i) for i in range(rp.mode_combo.count())] == [
        "A. Qwen + YOLO + SAM", "B. YOLO + SAM",
    ]
    assert "Qwen" in rp.gpt_status_lbl.text()
    assert aa.method_combo.count() == 2
    assert AdapterType.GPT_VISION.value not in ModelAdapterFactory.supported_types()
    assert AdapterType.GEMINI_VISION.value not in ModelAdapterFactory.supported_types()

    win.navigate_to("settings_providers")
    sp = win._pages["settings"]
    sp.ollama_model_id_edit.setText("qwen2.5vl:3b")
    saved = sp.save_ollama_settings(show_dialog=False)
    assert saved is not None and saved.model_id == "qwen2.5vl:3b"
    win.close()


def test_ollama_unreachable_message() -> None:
    def _refused(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(_refused)
    client = OllamaApiClient(http_client_factory=lambda t: httpx.Client(transport=transport, timeout=t))
    with pytest.raises(InferenceError, match="Ollama server is not reachable"):
        client.list_models(DEFAULT_OLLAMA_BASE_URL)
