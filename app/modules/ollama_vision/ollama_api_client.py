"""Local Ollama HTTP REST API client wrapper for Qwen2.5-VL / Qwen3-VL and multimodal vision models."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np
from pydantic import BaseModel

from app.core.exceptions import InferenceError, JobCancelledError
from app.core.logging_config import get_logger
from app.modules.gpt_vision.gpt_api_client import (
    ConnectionTestResult,
    TokenUsageSummary,
    _sleep_with_cancel,
)
from app.modules.gpt_vision.gpt_prediction_schema import GptImagePredictionResponse
from app.modules.gpt_vision.gpt_prompt_builder import (
    build_detection_instructions,
    build_detection_user_prompt,
)
from app.modules.ollama_vision.ollama_settings import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL_ID,
    normalize_ollama_base_url,
)
from app.workers.base_worker import CancellationToken

logger = get_logger("ollama_vision.client")
TModel = TypeVar("TModel", bound=BaseModel)


def _encode_bgr_jpeg_b64(image_bgr: np.ndarray, quality: int = 90) -> str:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise InferenceError("Cannot send an empty or invalid image buffer to Ollama Vision.")
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok or buf is None:
        raise InferenceError("Failed to JPEG-encode image for Ollama Vision.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _strip_json_code_fence(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _extract_ollama_usage(payload: dict[str, Any]) -> TokenUsageSummary:
    in_tok = int(payload.get("prompt_eval_count") or 0)
    out_tok = int(payload.get("eval_count") or 0)
    return TokenUsageSummary(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
    )


def _model_is_installed(target_model: str, installed_names: list[str]) -> bool:
    norm_target = target_model.strip().lower()
    if not norm_target:
        return False
    norm_installed = {m.strip().lower() for m in installed_names if m and m.strip()}
    if norm_target in norm_installed:
        return True
    if ":" not in norm_target and f"{norm_target}:latest" in norm_installed:
        return True
    return False


def find_ollama_executable() -> Path | None:
    """Locate an installed local `ollama` CLI binary if available."""
    on_path = shutil.which("ollama")
    if on_path:
        return Path(on_path)
    candidates = [
        Path(r"D:\ollama\app\ollama.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Ollama" / "ollama.exe",
    ]
    for cand in candidates:
        if str(cand) and cand.is_file():
            return cand
    return None


def _is_loopback_url(norm_url: str) -> bool:
    host = (urlparse(norm_url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _maybe_start_local_ollama(norm_url: str, wait_sec: float = 6.0) -> bool:
    """Attempt to start local `ollama serve` on loopback endpoints when installed."""
    if not _is_loopback_url(norm_url):
        return False
    exe = find_ollama_executable()
    if exe is None:
        return False
    env = os.environ.copy()
    d_models = Path(r"D:\ollama-models")
    if not env.get("OLLAMA_MODELS") and d_models.exists():
        env["OLLAMA_MODELS"] = str(d_models)
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    try:
        subprocess.Popen(
            [str(exe), "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
    except Exception:
        return False

    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{norm_url}/api/tags", timeout=1.0)
            if r.status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def _normalize_qwen_1000_boxes(resp: GptImagePredictionResponse) -> None:
    """Convert Qwen3-VL [0, 1000] relative integer boxes to [0.0, 1.0] when returned out of unit range."""
    for obj in resp.objects:
        b = obj.bbox
        vals = (float(b.x_min), float(b.y_min), float(b.x_max), float(b.y_max))
        if max(vals) > 1.25 and max(vals) <= 1000.0 and min(vals) >= 0.0:
            b.x_min = vals[0] / 1000.0
            b.y_min = vals[1] / 1000.0
            b.x_max = vals[2] / 1000.0
            b.y_max = vals[3] / 1000.0


def _requires_think_prefill_bypass(model_id: str) -> bool:
    low = model_id.strip().lower()
    return "qwen3" in low and "instruct" not in low


def _build_chat_payload(
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    format_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble an Ollama `/api/chat` payload, disabling thinking only for thinking models."""
    final_messages = list(messages)
    use_think_bypass = _requires_think_prefill_bypass(model_id)
    if use_think_bypass:
        final_messages.append({"role": "assistant", "content": "<think>\n</think>\n"})
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": final_messages,
        "stream": False,
        "options": options,
        "keep_alive": "5m",
    }
    if format_schema is not None:
        payload["format"] = format_schema
    if use_think_bypass:
        # Non-thinking models (e.g. qwen2.5vl:3b) reject the `think` parameter on `/api/chat`.
        payload["think"] = False
    return payload


class OllamaApiClient:
    """HTTP client communicating with a local/LAN Ollama server (`/api/tags`, `/api/chat`)."""

    def __init__(
        self,
        http_client_factory: Callable[[float], Any] | None = None,
        auto_start_local: bool | None = None,
    ) -> None:
        self._uses_default_factory = http_client_factory is None
        self._auto_start_local = self._uses_default_factory if auto_start_local is None else bool(auto_start_local)
        self._http_client_factory = http_client_factory or (lambda timeout: httpx.Client(timeout=timeout))

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        base_url: str,
        timeout_sec: float,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_url = normalize_ollama_base_url(base_url)
        url = f"{norm_url}{path}"
        tried_start = False

        while True:
            client = self._http_client_factory(float(timeout_sec))
            try:
                if hasattr(client, "request"):
                    resp = client.request(method, url, json=json_body) if json_body is not None else client.request(method, url)
                elif method.upper() == "GET":
                    resp = client.get(url)
                else:
                    resp = client.post(url, json=json_body)
            except httpx.ConnectError as exc:
                if self._auto_start_local and not tried_start and _maybe_start_local_ollama(norm_url):
                    tried_start = True
                    continue
                raise InferenceError(
                    f"Ollama server is not reachable at {norm_url}. Start Ollama or run 'ollama serve'."
                ) from exc
            except httpx.TimeoutException as exc:
                raise InferenceError(
                    f"Local Ollama inference timed out after {int(timeout_sec)}s. "
                    "On CPU/8 GB RAM, close heavy apps or increase timeout in Settings."
                ) from exc
            except Exception as exc:
                raise InferenceError(f"Ollama HTTP request failed: {exc}") from exc
            finally:
                if hasattr(client, "close"):
                    try:
                        client.close()
                    except Exception:
                        pass

            if getattr(resp, "status_code", 200) >= 400:
                detail = ""
                try:
                    err_json = resp.json()
                    if isinstance(err_json, dict) and err_json.get("error"):
                        detail = str(err_json["error"])
                except Exception:
                    detail = str(getattr(resp, "text", "") or "")
                raise InferenceError(f"Ollama API error ({resp.status_code}): {detail or 'request failed'}")

            data = resp.json()
            if not isinstance(data, dict):
                raise InferenceError("Ollama returned an unexpected non-JSON object response.")
            if data.get("error"):
                raise InferenceError(f"Ollama API returned error: {data['error']}")
            return data

    def list_models(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_sec: float = 5.0,
    ) -> list[str]:
        """Return model tags installed in the Ollama daemon (`/api/tags`)."""
        data = self._request_json("GET", "/api/tags", base_url=base_url, timeout_sec=timeout_sec)
        models = data.get("models")
        out: list[str] = []
        for entry in models or []:
            if isinstance(entry, dict) and entry.get("name"):
                out.append(str(entry["name"]))
        return out

    def test_connection(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model_id: str = DEFAULT_OLLAMA_MODEL_ID,
        timeout_sec: float = 45.0,
    ) -> ConnectionTestResult:
        """Verify local Ollama server reachability, installed model tag, and chat responsiveness."""
        target_model = (model_id or DEFAULT_OLLAMA_MODEL_ID).strip() or DEFAULT_OLLAMA_MODEL_ID
        norm_url = normalize_ollama_base_url(base_url)
        t0 = time.perf_counter()
        try:
            installed = self.list_models(norm_url, timeout_sec=min(float(timeout_sec), 10.0))
            if installed and not _model_is_installed(target_model, installed):
                return ConnectionTestResult(
                    ok=False,
                    model_id=target_model,
                    status="error",
                    message=(
                        f"Ollama is running at {norm_url}, but '{target_model}' is not pulled yet. "
                        f"Run: ollama pull {target_model}"
                    ),
                )
            if not installed:
                return ConnectionTestResult(
                    ok=False,
                    model_id=target_model,
                    status="error",
                    message=(
                        f"Ollama is running at {norm_url}, but no models are installed yet. "
                        f"Run: ollama pull {target_model}"
                    ),
                )

            chat_payload = _build_chat_payload(
                model_id=target_model,
                messages=[{"role": "user", "content": "Reply with OK."}],
                options={"num_predict": 8, "temperature": 0.0},
            )
            data = self._request_json(
                "POST",
                "/api/chat",
                base_url=norm_url,
                timeout_sec=float(timeout_sec),
                json_body=chat_payload,
            )
            usage = _extract_ollama_usage(data)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return ConnectionTestResult(
                ok=True,
                model_id=target_model,
                status="connected",
                message=f"Connected successfully to local Ollama ({target_model}) in {latency_ms:.0f} ms.",
                latency_ms=latency_ms,
                usage=usage,
            )
        except Exception as exc:
            return ConnectionTestResult(
                ok=False,
                model_id=target_model,
                status="error",
                message=str(exc),
            )

    def generate_structured(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model_id: str = DEFAULT_OLLAMA_MODEL_ID,
        prompt_text: str,
        images_bgr: list[np.ndarray],
        schema_cls: type[TModel],
        instructions: str = "",
        timeout_sec: float = 180.0,
        retry_count: int = 1,
        token: CancellationToken | None = None,
    ) -> tuple[TModel, TokenUsageSummary]:
        """Run a multimodal Ollama `/api/chat` call constrained by Pydantic JSON Schema."""
        if token is not None:
            token.check_point()

        norm_url = normalize_ollama_base_url(base_url)
        target_model = (model_id or DEFAULT_OLLAMA_MODEL_ID).strip() or DEFAULT_OLLAMA_MODEL_ID
        encoded_images = [_encode_bgr_jpeg_b64(im) for im in images_bgr]

        messages: list[dict[str, Any]] = []
        if instructions and instructions.strip():
            messages.append({"role": "system", "content": instructions.strip()})
        user_msg: dict[str, Any] = {"role": "user", "content": prompt_text}
        if encoded_images:
            user_msg["images"] = encoded_images
        messages.append(user_msg)

        payload = _build_chat_payload(
            model_id=target_model,
            messages=messages,
            format_schema=schema_cls.model_json_schema(),
            options={
                # Three reference contact sheets can exceed Ollama's 4096-token default.
                "num_ctx": 8192,
                "temperature": 0.1,
                "repeat_penalty": 1.2,
                "repeat_last_n": 256,
                "num_predict": 1024,
            },
        )

        max_attempts = max(1, int(retry_count) + 1)
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            if token is not None:
                token.check_point()
            try:
                data = self._request_json(
                    "POST",
                    "/api/chat",
                    base_url=norm_url,
                    json_body=payload,
                    timeout_sec=float(timeout_sec),
                )
                msg = data.get("message") if isinstance(data.get("message"), dict) else {}
                raw_text = _strip_json_code_fence(str(msg.get("content") or ""))
                if not raw_text:
                    raise InferenceError(f"Ollama ({target_model}) returned an empty structured response.")
                parsed = schema_cls.model_validate_json(raw_text)
                return parsed, _extract_ollama_usage(data)
            except JobCancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                non_retryable = any(
                    tok in err_str.lower()
                    for tok in (
                        "not reachable",
                        "not found",
                        "404",
                        "invalid ollama base url",
                        "exceeds the available context size",
                    )
                )
                if non_retryable or attempt >= (max_attempts - 1):
                    break
                logger.warning("Transient Ollama error (attempt %d/%d): %s", attempt + 1, max_attempts, err_str)
                _sleep_with_cancel(min(3.0, 0.8 * (attempt + 1)), token)

        raise InferenceError(f"Ollama Vision request failed: {last_exc}") from last_exc

    def analyze_image(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        image_bgr: np.ndarray,
        class_names: list[str],
        model_id: str = DEFAULT_OLLAMA_MODEL_ID,
        timeout_sec: float = 240.0,
        retry_count: int = 1,
        custom_instructions: str = "",
        token: CancellationToken | None = None,
    ) -> tuple[GptImagePredictionResponse, TokenUsageSummary]:
        """Run strict single-image structured object detection via local Ollama Vision."""
        cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
        if not cleaned_classes:
            raise InferenceError("At least one project class is required for Ollama Vision prediction.")
        h, w = image_bgr.shape[:2]
        local_guidance = (
            "Output normalized [0.0, 1.0] decimals (not 0-1000 integers); list distinct non-overlapping objects without duplicates."
        )
        merged_extra = f"{custom_instructions.strip()}\n{local_guidance}".strip() if custom_instructions else local_guidance
        instr = build_detection_instructions(cleaned_classes, merged_extra)
        prompt = build_detection_user_prompt(cleaned_classes, w, h, custom_instructions)
        parsed, usage = self.generate_structured(
            base_url=base_url,
            model_id=(model_id or DEFAULT_OLLAMA_MODEL_ID).strip(),
            prompt_text=prompt,
            images_bgr=[image_bgr],
            schema_cls=GptImagePredictionResponse,
            instructions=instr,
            timeout_sec=float(timeout_sec),
            retry_count=retry_count,
            token=token,
        )
        _normalize_qwen_1000_boxes(parsed)
        return parsed, usage
