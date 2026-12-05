"""Unit & UI integration tests for Google Gemini Vision integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pytest

from app.core.annotation_types import ProviderType, TaskType
from app.core.context import AppContext
from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
from app.modules.gemini_vision.gemini_settings import (
    DEFAULT_GEMINI_MODEL_ID,
    GeminiSettingsManager,
)
from app.modules.gpt_vision.gpt_prediction_schema import (
    GptBox2D,
    GptDetectedObject,
    GptImagePredictionResponse,
)
from app.modules.gpt_vision.gpt_settings import sanitize_secrets
from app.modules.model_adapters.base import AdapterType
from app.modules.model_adapters.factory import ModelAdapterFactory
from app.ui.main_window import MainWindow
from app.ui.widgets.auto_annotate_dialog import AutoAnnotateUnannotatedDialog


def test_gemini_key_file_and_secret_sanitization(app_ctx: AppContext, tmp_path: Path) -> None:
    key_file = tmp_path / "gemini-api-key.txt"
    fake_secret = "AIzaSyTestGeminiKey1234567890"
    key_file.write_text(f"{fake_secret}\n", encoding="utf-8")

    mgr = GeminiSettingsManager(app_ctx.settings_repo, api_key_file=key_file)
    key, src = mgr.get_api_key_with_source()
    assert key == fake_secret
    assert src == "file"

    summary = mgr.key_source_summary()
    assert fake_secret not in summary
    assert "gemini-api-key.txt" in summary
    assert "[REDACTED_API_KEY]" in sanitize_secrets(f"Bad key {fake_secret}")


@pytest.mark.skip(reason="Gemini was removed from the desktop app.")
def test_gemini_client_and_adapter_and_registry(app_ctx: AppContext, tmp_path: Path) -> None:
    assert AdapterType.GEMINI_VISION.value in ModelAdapterFactory.supported_types()

    fake_secret = "AIzaSyFakeClientKey987654321"
    parsed_ok = GptImagePredictionResponse(
        objects=[
            GptDetectedObject(
                class_name="part",
                bbox=GptBox2D(x_min=0.1, y_min=0.2, x_max=0.6, y_max=0.8),
                model_estimated_confidence=0.91,
                uncertainty_level="low",
                description="Metallic part",
            )
        ]
    )

    class FakeModels:
        def generate_content(self, **kwargs):
            if kwargs.get("contents") == "Reply with OK.":
                return SimpleNamespace(
                    text="OK",
                    usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=1, total_token_count=6),
                )
            return SimpleNamespace(
                parsed=parsed_ok,
                usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=40, total_token_count=240),
            )

    client = GeminiApiClient(client_factory=lambda _k: SimpleNamespace(models=FakeModels()))
    conn = client.test_connection(fake_secret, DEFAULT_GEMINI_MODEL_ID)
    assert conn.ok is True
    assert conn.status == "connected"
    assert conn.usage.total_tokens == 6

    app_ctx.inference_engine.gemini_api_client = client
    rec = app_ctx.model_registry.register_gemini_vision_provider(config={"api_key": fake_secret})
    assert rec.adapter_type == AdapterType.GEMINI_VISION.value
    assert rec.is_available is True

    img = np.full((200, 300, 3), 100, dtype=np.uint8)
    anns = app_ctx.inference_engine.predict_image_array(
        model_id=rec.id,
        image_bgr=img,
        image_id="img1",
        expected_task=TaskType.DETECTION,
        class_names=["part"],
    )
    assert len(anns) == 1
    assert anns[0].class_name == "part"
    assert anns[0].provider_type == ProviderType.GEMINI.value
    assert anns[0].bbox == [30.0, 40.0, 180.0, 160.0]


@pytest.mark.skip(reason="Gemini was removed from the desktop app.")
def test_reference_prediction_ui_gemini_provider_toggle(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    key_file = tmp_path / "gemini-api-key.txt"
    key_file.write_text("AIzaSyUiTestGeminiKey123456", encoding="utf-8")
    app_ctx.gemini_settings_manager.api_key_file = key_file

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("ref_predict")
    page = win._pages["ref_predict"]

    g_idx = page.vision_provider_combo.findData("gemini")
    assert g_idx >= 0
    page.vision_provider_combo.setCurrentIndex(g_idx)

    assert "gemini-api-key.txt" in page.gpt_status_lbl.text()
    assert DEFAULT_GEMINI_MODEL_ID in page.gpt_model_combo.currentText()
    win.close()


def test_auto_annotate_unannotated_buttons_in_datasets_and_studio(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    import cv2

    proj = app_ctx.project_manager.create_project("Unann UI", TaskType.SEGMENTATION.value)
    app_ctx.class_manager.add_class(proj.id, "item")
    d = tmp_path / "uimgs"
    d.mkdir()
    cv2.imwrite(str(d / "u1.jpg"), np.full((120, 160, 3), 80, dtype=np.uint8))
    ds = app_ctx.dataset_manager.import_images(proj.id, [d], dataset_name="u_ds").dataset

    app_ctx.set_active_project(proj.id)
    app_ctx.active_dataset_id = ds.id

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)

    # Check Datasets page has Status filter + Auto Annotate button
    win.navigate_to("datasets")
    ds_page = win._pages["datasets"]
    assert ds_page.auto_annotate_btn.text() == "Auto Annotate Unannotated..."
    assert ds_page.status_filter.findText("unannotated") >= 0
    ds_page.status_filter.setCurrentText("unannotated")
    assert ds_page.images_table.rowCount() == 1

    # Check Annotation Studio page has both Queue & Toolbar Auto Annotate buttons
    win.navigate_to("studio")
    st_page = win._pages["studio"]
    assert st_page.btn_auto_annotate_queue.isEnabled()
    assert st_page.btn_auto_annotate_toolbar.isEnabled()

    imgs = app_ctx.dataset_manager.list_images(ds.id)
    dlg = AutoAnnotateUnannotatedDialog(
        ctx=app_ctx,
        project_id=proj.id,
        dataset_id=ds.id,
        unannotated_images=imgs,
        current_image=imgs[0],
        parent=st_page,
    )
    qtbot.addWidget(dlg)
    params = dlg.params()
    assert params["target_image_ids"] == [imgs[0].id]
    dlg.close()
    win.close()


def test_gemini_vertex_key_routing_redaction_and_dns_message(monkeypatch) -> None:
    import google.genai as genai_pkg
    from app.core.exceptions import InferenceError
    import pytest

    aq_secret = "AQ.AbDummyVertexExpressKey_12345"
    assert "[REDACTED_API_KEY]" in sanitize_secrets(f"Bad AQ key {aq_secret}")

    captured_calls: list[dict] = []

    class FakeGenaiClient:
        def __init__(self, **kwargs):
            captured_calls.append(kwargs)

    monkeypatch.setattr(genai_pkg, "Client", FakeGenaiClient)
    GeminiApiClient._default_client_factory(aq_secret)
    assert captured_calls[-1] == {"vertexai": False, "api_key": aq_secret}
    GeminiApiClient._default_client_factory("AIzaSyStandardKey123456")
    assert captured_calls[-1] == {"vertexai": False, "api_key": "AIzaSyStandardKey123456"}

    def _dns_fail(**_kw):
        raise RuntimeError("[Errno 11001] getaddrinfo failed")

    dns_client = GeminiApiClient(client_factory=lambda _k: SimpleNamespace(models=SimpleNamespace(generate_content=_dns_fail)))
    with pytest.raises(InferenceError, match="offline local mode"):
        dns_client.generate_structured(
            api_key="AIzaSyStandardKey123456",
            model_id=DEFAULT_GEMINI_MODEL_ID,
            prompt_text="test",
            images_bgr=[],
            schema_cls=GptImagePredictionResponse,
        )
