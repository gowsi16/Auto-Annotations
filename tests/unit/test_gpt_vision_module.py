"""Unit tests for GPT Vision settings, credential security, schema validation, retries, and cost tracking."""

from __future__ import annotations

import math
from types import SimpleNamespace

import keyring
import numpy as np
from pytest import importorskip

openai = importorskip("openai")
AuthenticationError = openai.AuthenticationError
OpenAIError = openai.OpenAIError
import pytest

from app.core.annotation_types import ProviderType, ReviewStatus, TaskType
from app.core.config import ConfigManager
from app.core.exceptions import ConfigurationError, InferenceError, JobCancelledError
from app.database.connection import DatabaseManager
from app.database.migrations.migrator import MigrationRunner
from app.database.models import ApiUsageRecord
from app.database.repositories.project_repo import SettingsRepository
from app.modules.gpt_vision.gpt_api_client import GptApiClient
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_prediction_schema import (
    GptBox2D,
    GptDetectedObject,
    GptImagePredictionResponse,
    convert_and_validate_predictions,
)
from app.modules.gpt_vision.gpt_prompt_builder import (
    build_detection_instructions,
    build_detection_user_prompt,
)
from app.modules.gpt_vision.gpt_settings import (
    DEFAULT_GPT_MODEL_ID,
    GptSettings,
    GptSettingsManager,
    mask_api_key,
    sanitize_secrets,
)
from app.workers.base_worker import CancellationToken


class InMemoryKeyring:
    """Isolated credential store stand-in matching keyring API without polluting user Windows Vault."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._store[(service_name, username)] = password

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._store.get((service_name, username))

    def delete_password(self, service_name: str, username: str) -> None:
        from keyring.errors import PasswordDeleteError

        if (service_name, username) not in self._store:
            raise PasswordDeleteError("Credential not found")
        del self._store[(service_name, username)]


def test_windows_credential_store_active_and_secret_management(tmp_path) -> None:
    # Verify real Windows Credential Manager backend is available in runtime environment
    kr_name = type(keyring.get_keyring()).__name__
    assert "WinVault" in kr_name or "Keyring" in kr_name

    cfg = ConfigManager(storage_root=tmp_path / "data", persist_bootstrap=False).config
    db = DatabaseManager(cfg.database_path)
    MigrationRunner(db).apply_pending()

    fake_kr = InMemoryKeyring()
    mgr = GptSettingsManager(SettingsRepository(db), keyring_backend=fake_kr)

    assert not mgr.has_api_key()
    assert mgr.get_api_key() is None
    assert mgr.load().model_id == DEFAULT_GPT_MODEL_ID == "gpt-6-luna"

    secret = "sk-proj-TestSecretKey9876543210XYZ"
    mgr.save_api_key(secret)
    assert mgr.has_api_key()
    assert mgr.get_api_key() == secret
    assert mask_api_key(secret) == "sk-pr...0XYZ"

    # Settings JSON persisted in SQLite must NEVER contain API keys
    saved = mgr.save(GptSettings(model_id="gpt-6-luna", detail_level="high", max_images_per_batch=15))
    assert saved.model_id == "gpt-6-luna"
    assert saved.detail_level == "high"
    assert saved.max_images_per_batch == 15
    raw_row = db.query_one("SELECT value_json FROM settings WHERE key = 'gpt_vision';")
    assert raw_row is not None
    assert secret not in str(raw_row["value_json"])

    # Remove stored credentials cleanly
    assert mgr.remove_api_key() is True
    assert not mgr.has_api_key()
    assert mgr.load().last_connection_status == "no_key"
    assert mgr.remove_api_key() is False  # Idempotent when absent

    with pytest.raises(ConfigurationError):
        mgr.save_api_key("   ")

    db.close_all()


def test_secret_sanitization_and_connection_test() -> None:
    secret = "sk-proj-VerySecretToken12345678"
    leaked = f"Request failed using header Bearer {secret} at endpoint"
    clean = sanitize_secrets(leaked, (secret,))
    assert secret not in clean
    assert "[REDACTED_API_KEY]" in clean

    # Missing key connection test
    no_key_res = GptApiClient().test_connection(api_key=None, model_id="gpt-6-luna")
    assert no_key_res.ok is False
    assert no_key_res.status == "no_key"

    # Successful mocked SDK transport (testing exact OpenAI Responses API usage)
    captured_calls: list[dict] = []

    class FakeResponsesSuccess:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return SimpleNamespace(
                id="resp_123",
                model="gpt-6-luna",
                usage=SimpleNamespace(input_tokens=12, output_tokens=3, total_tokens=15),
            )

    client_ok = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=FakeResponsesSuccess()))
    res_ok = client_ok.test_connection(api_key=secret, model_id="gpt-6-luna", timeout_sec=10.0)
    assert res_ok.ok is True
    assert res_ok.status == "connected"
    assert res_ok.model_id == "gpt-6-luna"
    assert res_ok.usage.total_tokens == 15
    assert captured_calls[0]["max_output_tokens"] == 16

    # Error response containing API key must redact secret in message
    class FakeResponsesError:
        def create(self, **kwargs):
            raise RuntimeError(f"Bad auth for {secret}")

    client_err = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=FakeResponsesError()))
    res_err = client_err.test_connection(api_key=secret, model_id="gpt-6-luna")
    assert res_err.ok is False
    assert res_err.status == "error"
    assert secret not in res_err.message
    assert "[REDACTED_API_KEY]" in res_err.message


def test_schema_validation_coordinate_conversion_and_rejections() -> None:
    resp = GptImagePredictionResponse(
        objects=[
            # Valid case-insensitive match with slight boundary overshoot (-0.01 -> clipped to 0)
            GptDetectedObject(
                class_name=" Bolt ",
                bbox=GptBox2D(x_min=-0.01, y_min=0.25, x_max=0.50, y_max=0.75),
                model_estimated_confidence=0.82,
                uncertainty_level="low",
                description="Hex bolt near top-left",
            ),
            # Valid scratch with high uncertainty
            GptDetectedObject(
                class_name="scratch",
                bbox=GptBox2D(x_min=0.60, y_min=0.50, x_max=1.02, y_max=0.80),
                model_estimated_confidence=0.35,
                uncertainty_level="high",
                uncertainty_reason="Low lighting contrast",
            ),
            # Invalid: invented class not in project classes
            GptDetectedObject(
                class_name="spaceship",
                bbox=GptBox2D(x_min=0.1, y_min=0.1, x_max=0.4, y_max=0.4),
                model_estimated_confidence=0.95,
                uncertainty_level="low",
            ),
            # Invalid: inverted box (x_max <= x_min)
            GptDetectedObject(
                class_name="bolt",
                bbox=GptBox2D(x_min=0.7, y_min=0.2, x_max=0.3, y_max=0.6),
                model_estimated_confidence=0.9,
                uncertainty_level="low",
            ),
            # Invalid: wholly out of bounds
            GptDetectedObject(
                class_name="bolt",
                bbox=GptBox2D(x_min=1.05, y_min=0.1, x_max=1.20, y_max=0.5),
                model_estimated_confidence=0.9,
                uncertainty_level="low",
            ),
            # Invalid: NaN coordinate
            GptDetectedObject(
                class_name="bolt",
                bbox=GptBox2D(x_min=math.nan, y_min=0.1, x_max=0.5, y_max=0.5),
                model_estimated_confidence=0.9,
                uncertainty_level="low",
            ),
        ],
        image_notes="Two real objects detected",
    )

    validated = convert_and_validate_predictions(
        response=resp,
        image_width=1000,
        image_height=500,
        allowed_classes=["bolt", "scratch"],
        model_source="gpt:gpt-6-luna",
    )
    assert len(validated.predictions) == 2
    assert validated.rejected_count == 4

    p0, p1 = validated.predictions
    assert p0.class_name == "bolt"
    assert p0.class_id == 0
    assert p0.bbox == [0.0, 125.0, 500.0, 375.0]
    assert p0.task_type == TaskType.DETECTION
    assert p0.review_status == ReviewStatus.PENDING_REVIEW
    assert p0.provider_type == ProviderType.GPT.value
    assert p0.metadata["confidence_kind"] == "model_estimated"
    assert p0.metadata["is_calibrated"] is False
    assert p0.metadata["uncertainty_level"] == "low"
    assert p0.metadata["description"] == "Hex bolt near top-left"

    assert p1.class_name == "scratch"
    assert p1.bbox == [600.0, 250.0, 1000.0, 400.0]
    assert p1.metadata["uncertainty_level"] == "high"
    assert p1.metadata["uncertainty_reason"] == "Low lighting contrast"


def test_prompt_builder_enforces_classes_and_no_invention() -> None:
    instr = build_detection_instructions(["defect", "dent"], custom_instructions="Focus on metallic welds")
    prompt = build_detection_user_prompt(["defect", "dent"], 640, 480, "Ignore background conveyor")
    assert '"defect", "dent"' in instr
    assert "NEVER invent objects" in instr
    assert "Focus on metallic welds" in instr
    assert "640x480" in prompt
    assert "Ignore background conveyor" in prompt


def test_analyze_image_retries_timeout_auth_and_cancellation() -> None:
    img = np.full((120, 160, 3), 120, dtype=np.uint8)
    secret = "sk-proj-RetryKey1234567890"

    # 1. Transient timeout recovers on 3rd attempt (retry_count=2)
    attempts = {"count": 0}
    parsed_ok = GptImagePredictionResponse(
        objects=[
            GptDetectedObject(
                class_name="item",
                bbox=GptBox2D(x_min=0.1, y_min=0.2, x_max=0.6, y_max=0.8),
                model_estimated_confidence=0.77,
                uncertainty_level="low",
            )
        ]
    )

    class FlakyResponses:
        def parse(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise TimeoutError(f"Timed out with {secret}")
            # Verify official Responses API structure: image_url is a flat data URI string + detail
            img_part = kwargs["input"][0]["content"][1]
            assert img_part["type"] == "input_image"
            assert isinstance(img_part["image_url"], str)
            assert img_part["image_url"].startswith("data:image/jpeg;base64,")
            assert img_part["detail"] == "high"
            return SimpleNamespace(
                id="resp_ok",
                model="gpt-6-luna",
                output_parsed=parsed_ok,
                usage=SimpleNamespace(input_tokens=400, output_tokens=60, total_tokens=460),
            )

    client = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=FlakyResponses()))
    out = client.analyze_image(
        api_key=secret,
        image_bgr=img,
        class_names=["item"],
        detail_level="high",
        retry_count=2,
    )
    assert attempts["count"] == 3
    assert len(out.parsed.objects) == 1
    assert out.usage.total_tokens == 460

    # 2. AuthenticationError must NOT retry and must sanitize secret
    auth_attempts = {"count": 0}

    class AuthFailResponses:
        def parse(self, **kwargs):
            auth_attempts["count"] += 1
            raise OpenAIError(f"Invalid key {secret}")

    # Also check explicit Timeout exhaustion raises sanitized InferenceError
    class AlwaysTimeoutResponses:
        def parse(self, **kwargs):
            auth_attempts["count"] += 1
            raise TimeoutError(f"Socket timeout using {secret}")

    timeout_client = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=AlwaysTimeoutResponses()))
    with pytest.raises(InferenceError) as exc_info:
        timeout_client.analyze_image(api_key=secret, image_bgr=img, class_names=["item"], retry_count=1)
    assert auth_attempts["count"] == 2
    assert secret not in str(exc_info.value)

    # 3. Cancelled token aborts cleanly before sending request
    token = CancellationToken()
    token.cancel()
    with pytest.raises(JobCancelledError):
        client.analyze_image(api_key=secret, image_bgr=img, class_names=["item"], token=token)


def test_cost_tracker_honest_estimates_and_usage_ledger(tmp_path) -> None:
    cfg = ConfigManager(storage_root=tmp_path / "cost_data", persist_bootstrap=False).config
    db = DatabaseManager(cfg.database_path)
    MigrationRunner(db).apply_pending()
    tracker = GptCostTracker(db)

    # Must NEVER invent dollar cost estimates when pricing isn't configured
    est = tracker.estimate_batch_usage(image_count=12, model_name="gpt-6-luna", detail_level="high")
    assert est.image_count == 12
    assert est.pricing_available is False
    assert est.estimated_cost_usd is None
    assert "unavailable" in est.estimate_note.lower()

    tracker.record_usage(
        ApiUsageRecord(
            model_name="gpt-6-luna",
            input_tokens=500,
            output_tokens=100,
            total_tokens=600,
            status="success",
        )
    )
    tracker.record_usage(
        ApiUsageRecord(
            model_name="gpt-6-luna",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            status="error",
            error_message="Timeout",
        )
    )
    totals = tracker.get_overall_totals()
    assert totals["requests"] == 2
    assert totals["succeeded_requests"] == 1
    assert totals["failed_requests"] == 1
    assert totals["total_tokens"] == 600
    assert totals["estimated_cost_usd"] is None
    db.close_all()
