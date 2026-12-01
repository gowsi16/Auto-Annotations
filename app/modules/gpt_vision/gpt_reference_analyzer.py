"""Reference visual knowledge extraction and local SQLite caching for GPT Vision."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.annotation_types import new_uuid, utc_now_iso
from app.core.config import AppConfig
from app.core.exceptions import InferenceError, JobCancelledError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, ApiUsageRecord, ImageRecord
from app.modules.gpt_vision.gpt_api_client import (
    TokenUsageSummary,
    encode_image_bgr_to_data_url,
    extract_token_usage,
)
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_settings import (
    DEFAULT_GPT_MODEL_ID,
    GptSettingsManager,
    sanitize_secrets,
)
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import CancellationToken

logger = get_logger("gpt_vision.ref_analyzer")


class ReferenceClassKnowledge(BaseModel):
    """Visual characteristics extracted from annotated reference examples for one class."""

    class_name: str
    appearance: str = Field(description="Colors, textures, surface markings, and visual appearance.")
    shape_and_structure: str = Field(description="Shape geometry, sub-parts, proportions, and scale.")
    class_differences: str = Field(description="Key traits separating this class from other project classes.")
    annotation_boundaries: str = Field(description="How tightly bboxes/polygons wrap instances in reference examples.")
    similarity_cues: str = Field(description="Reliable matching cues when spotting objects in new target images.")


class ReferenceAnalysisResponse(BaseModel):
    """Structured GPT visual understanding synthesized from the annotated reference set."""

    class_profiles: list[ReferenceClassKnowledge] = Field(default_factory=list)
    global_visual_summary: str = Field(
        default="",
        description="Overall scene/domain characteristics across the reference set.",
    )
    annotation_guidelines: str = Field(
        default="",
        description="Consensus labeling rules observed across reference bounding boxes and masks.",
    )
    ambiguous_cases_note: str = Field(
        default="",
        description="Common occlusion, lighting, or lookalike edge cases to watch for.",
    )


@dataclass(slots=True)
class CachedReferenceKnowledge:
    """Persisted visual knowledge bundle paired with fingerprint & token telemetry."""

    project_id: str
    dataset_id: str
    model_name: str
    reference_fingerprint: str
    reference_count: int
    classes: list[str]
    analysis: ReferenceAnalysisResponse
    from_cache: bool = False
    usage: TokenUsageSummary = field(default_factory=TokenUsageSummary)
    updated_at: str = ""

    def format_prompt_context(self) -> str:
        """Render concise, token-efficient textual context reused across target image predictions."""
        lines = [
            f"Cached Reference Visual Guide (synthesized from {self.reference_count} annotated reference images):",
            f"Allowed Classes: {', '.join(self.classes)}",
        ]
        if self.analysis.global_visual_summary:
            lines.append(f"Domain Summary: {self.analysis.global_visual_summary}")
        if self.analysis.annotation_guidelines:
            lines.append(f"Boundary Convention: {self.analysis.annotation_guidelines}")
        for prof in self.analysis.class_profiles:
            lines.extend(
                [
                    f"- Class '{prof.class_name}':",
                    f"  * Appearance/Colors/Texture: {prof.appearance}",
                    f"  * Shape/Structure: {prof.shape_and_structure}",
                    f"  * Class Differences: {prof.class_differences}",
                    f"  * Annotation Boundaries: {prof.annotation_boundaries}",
                    f"  * Target Matching Cues: {prof.similarity_cues}",
                ]
            )
        if self.analysis.ambiguous_cases_note:
            lines.append(f"Ambiguity Caution: {self.analysis.ambiguous_cases_note}")
        return "\n".join(lines)


def compute_reference_fingerprint(
    ref_images: list[ImageRecord],
    anns_by_img: dict[str, list[AnnotationRecord]],
    model_name: str,
) -> str:
    """Compute stable SHA-256 fingerprint across reference image hashes, geometry, classes, and model."""
    h = hashlib.sha256()
    h.update(model_name.strip().encode("utf-8"))
    for im in sorted(ref_images, key=lambda x: x.id):
        h.update(f"{im.id}|{im.sha256}|{im.width}x{im.height}".encode("utf-8"))
        for a in sorted(anns_by_img.get(im.id, []), key=lambda x: x.id):
            box = [round(v, 1) for v in (a.bbox or [])]
            has_poly = 1 if a.polygon else 0
            h.update(f"{a.class_name}|{box}|{has_poly}".encode("utf-8"))
    return h.hexdigest()


def render_annotated_preview(
    image_bgr: np.ndarray,
    annotations: list[AnnotationRecord],
    show_labels: bool = True,
) -> np.ndarray:
    """Render clear class-colored boxes, translucent polygons, and labels onto an image copy."""
    vis = image_bgr.copy()
    palette = [
        (56, 189, 248),
        (16, 185, 129),
        (245, 158, 11),
        (168, 85, 247),
        (244, 63, 94),
        (34, 211, 238),
    ]
    for ann in annotations:
        color = palette[abs(hash(ann.class_name)) % len(palette)]
        if ann.polygon:
            overlay = vis.copy()
            for ring in ann.polygon:
                if len(ring) >= 3:
                    pts = np.array(ring, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(overlay, [pts], color)
                    cv2.polylines(vis, [pts], True, color, 2)
            vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
        if ann.bbox and len(ann.bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in ann.bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            if show_labels:
                label = ann.class_name
                if ann.confidence is not None:
                    label += f" {ann.confidence:.2f}"
                cv2.putText(
                    vis,
                    label,
                    (max(2, x1), max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )
    return vis


def build_reference_contact_sheets(
    ref_images: list[ImageRecord],
    anns_by_img: dict[str, list[AnnotationRecord]],
    max_per_sheet: int = 6,
    max_sheets: int = 3,
    tile_size: tuple[int, int] = (384, 288),
) -> tuple[list[np.ndarray], list[str]]:
    """Pack up to 10-100 annotated reference examples cleanly into compact visual grids."""
    # Prioritize class diversity and annotated examples so large 10-100 reference sets stay covered cleanly
    scored: list[tuple[int, ImageRecord]] = []
    for im in ref_images:
        anns = anns_by_img.get(im.id, [])
        scored.append((len(anns), im))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    max_tiles = max_per_sheet * max_sheets
    chosen = [im for _, im in scored[:max_tiles]]
    tw, th = tile_size
    sheets: list[np.ndarray] = []
    summaries: list[str] = []

    for s_start in range(0, len(chosen), max_per_sheet):
        chunk = chosen[s_start : s_start + max_per_sheet]
        cols = min(3, max(1, len(chunk)))
        rows = (len(chunk) + cols - 1) // cols
        canvas = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
        sheet_notes: list[str] = []

        for idx, im in enumerate(chunk):
            r = idx // cols
            c = idx % cols
            anns = anns_by_img.get(im.id, [])
            bgr = load_image_bgr(Path(im.file_path))
            if bgr is None:
                continue
            rendered = render_annotated_preview(bgr, anns, show_labels=True)
            resized = cv2.resize(rendered, (tw, th), interpolation=cv2.INTER_AREA)
            y0, x0 = r * th, c * tw
            canvas[y0 : y0 + th, x0 : x0 + tw] = resized
            cv2.putText(
                canvas,
                f"#{s_start + idx + 1}: {im.file_name}",
                (x0 + 6, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            cls_summary = ", ".join(
                f"{a.class_name}[bbox={a.bbox}, poly={'yes' if a.polygon else 'no'}]"
                for a in anns[:6]
            )
            sheet_notes.append(f"Ref #{s_start + idx + 1} ({im.file_name}, {im.width}x{im.height}): {cls_summary or 'background'}")

        sheets.append(canvas)
        summaries.append("\n".join(sheet_notes))

    return sheets, summaries


class GptReferenceAnalyzer:
    """Analyzes 10-100 annotated reference examples once and caches reusable class knowledge locally."""

    def __init__(
        self,
        db: DatabaseManager,
        app_config: AppConfig,
        settings_manager: GptSettingsManager,
        cost_tracker: GptCostTracker | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
        gemini_settings_manager: Any | None = None,
        gemini_client: Any | None = None,
    ) -> None:
        self.db = db
        self.app_config = app_config
        self.settings_manager = settings_manager
        self.cost_tracker = cost_tracker or GptCostTracker(db)
        self._client_factory = client_factory
        self.gemini_settings_manager = gemini_settings_manager
        self.gemini_client = gemini_client

    def _create_openai_client(self, api_key: str, timeout_sec: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, timeout_sec)
        from openai import OpenAI

        return OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=0)

    def get_cached(
        self,
        project_id: str,
        dataset_id: str,
        fingerprint: str,
        model_name: str,
    ) -> CachedReferenceKnowledge | None:
        row = self.db.query_one(
            """
            SELECT * FROM reference_knowledge_cache
            WHERE project_id = ? AND dataset_id = ? AND reference_fingerprint = ? AND model_name = ?
            LIMIT 1;
            """,
            (project_id, dataset_id, fingerprint, model_name),
        )
        if row is None:
            return None
        try:
            knowledge_dict = json.loads(str(row["knowledge_json"] or "{}"))
            classes = json.loads(str(row["classes_json"] or "[]"))
            usage_dict = json.loads(str(row["token_usage_json"] or "{}"))
            analysis = ReferenceAnalysisResponse.model_validate(knowledge_dict)
            return CachedReferenceKnowledge(
                project_id=project_id,
                dataset_id=dataset_id,
                model_name=model_name,
                reference_fingerprint=fingerprint,
                reference_count=int(row["reference_count"]),
                classes=[str(c) for c in classes],
                analysis=analysis,
                from_cache=True,
                usage=TokenUsageSummary(
                    input_tokens=int(usage_dict.get("input_tokens", 0)),
                    output_tokens=int(usage_dict.get("output_tokens", 0)),
                    total_tokens=int(usage_dict.get("total_tokens", 0)),
                ),
                updated_at=str(row["updated_at"]),
            )
        except Exception as exc:
            logger.warning("Corrupt cached reference analysis ignored: %s", exc)
            return None

    def get_latest_for_dataset(self, project_id: str, dataset_id: str) -> CachedReferenceKnowledge | None:
        row = self.db.query_one(
            """
            SELECT * FROM reference_knowledge_cache
            WHERE project_id = ? AND dataset_id = ?
            ORDER BY updated_at DESC LIMIT 1;
            """,
            (project_id, dataset_id),
        )
        if row is None:
            return None
        return self.get_cached(
            project_id,
            dataset_id,
            str(row["reference_fingerprint"]),
            str(row["model_name"]),
        )

    def save_cache(self, item: CachedReferenceKnowledge) -> CachedReferenceKnowledge:
        now = utc_now_iso()
        item.updated_at = now
        knowledge_json = json.dumps(item.analysis.model_dump())
        classes_json = json.dumps(item.classes)
        usage_json = json.dumps(
            {
                "input_tokens": item.usage.input_tokens,
                "output_tokens": item.usage.output_tokens,
                "total_tokens": item.usage.total_tokens,
            }
        )
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO reference_knowledge_cache (
                    id, project_id, dataset_id, model_name, reference_fingerprint,
                    reference_count, classes_json, knowledge_json, token_usage_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, dataset_id, reference_fingerprint, model_name)
                DO UPDATE SET
                    reference_count = excluded.reference_count,
                    classes_json = excluded.classes_json,
                    knowledge_json = excluded.knowledge_json,
                    token_usage_json = excluded.token_usage_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    new_uuid(),
                    item.project_id,
                    item.dataset_id,
                    item.model_name,
                    item.reference_fingerprint,
                    item.reference_count,
                    classes_json,
                    knowledge_json,
                    usage_json,
                    now,
                    now,
                ),
            )
        # Mirror cleanly on disk in project workspace (non-secret reference metadata only)
        cache_path = self.app_config.projects_dir / item.project_id / "reference_analysis_cache.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "project_id": item.project_id,
                    "dataset_id": item.dataset_id,
                    "model_name": item.model_name,
                    "reference_fingerprint": item.reference_fingerprint,
                    "reference_count": item.reference_count,
                    "classes": item.classes,
                    "updated_at": now,
                    "analysis": item.analysis.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return item

    def analyze_or_load_cached(
        self,
        project_id: str,
        dataset_id: str,
        ref_images: list[ImageRecord],
        anns_by_img: dict[str, list[AnnotationRecord]],
        class_names: list[str],
        model_id: str | None = None,
        force_refresh: bool = False,
        token: CancellationToken | None = None,
        vision_provider: str = "openai",
    ) -> CachedReferenceKnowledge:
        """Analyze reference examples with GPT/Gemini once or return cached reference knowledge."""
        if not ref_images:
            raise InferenceError("At least one annotated reference image is required for reference analysis.")

        use_gemini = (vision_provider or "openai").strip().lower() == "gemini"
        if use_gemini:
            from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
            from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID

            gem_cfg = self.gemini_settings_manager.load() if self.gemini_settings_manager else None
            target_model = (model_id or (gem_cfg.model_id if gem_cfg else DEFAULT_GEMINI_MODEL_ID)).strip()
            cache_model_key = f"gemini:{target_model}"
        else:
            gpt_cfg = self.settings_manager.load()
            target_model = (model_id or gpt_cfg.model_id or DEFAULT_GPT_MODEL_ID).strip()
            cache_model_key = target_model

        fingerprint = compute_reference_fingerprint(ref_images, anns_by_img, cache_model_key)

        if not force_refresh:
            cached = self.get_cached(project_id, dataset_id, fingerprint, cache_model_key)
            if cached is not None:
                logger.info("Reusing cached reference analysis (%d refs, model=%s)", cached.reference_count, cache_model_key)
                return cached

        if token is not None:
            token.check_point()

        sheets, notes_blocks = build_reference_contact_sheets(ref_images, anns_by_img)
        if not sheets:
            raise InferenceError("Could not decode any reference images for reference analysis.")

        cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
        instructions = (
            "You are a senior computer vision annotator studying annotated reference examples.\n"
            f"Project classes: {', '.join(cleaned_classes) or '(infer from annotations)'}.\n"
            "Analyze the visual appearance, colors, textures, structural shape, class differences, "
            "tight bounding-box/polygon annotation boundaries, and target matching cues for each class.\n"
            "Output structured JSON capturing reusable visual knowledge so unseen target images can be "
            "compared cleanly without re-uploading these references."
        )
        prompt_text = (
            f"Below are {len(ref_images)} manually annotated reference examples shown with ground-truth overlays "
            f"(sampled into {len(sheets)} composite sheet(s)). Study every class carefully:\n\n"
            + "\n\n".join(notes_blocks)
        )

        if use_gemini:
            api_key = self.gemini_settings_manager.get_api_key() if self.gemini_settings_manager else None
            if not api_key:
                raise InferenceError(
                    "Gemini API key is not configured. Place your key in gemini-api-key.txt or save it in Settings."
                )
            g_client = self.gemini_client or GeminiApiClient()
            try:
                parsed, usage = g_client.generate_structured(
                    api_key=api_key,
                    model_id=target_model,
                    prompt_text=prompt_text,
                    images_bgr=sheets,
                    schema_cls=ReferenceAnalysisResponse,
                    instructions=instructions,
                    token=token,
                )
                self.cost_tracker.record_usage(
                    ApiUsageRecord(
                        provider="gemini",
                        model_name=target_model,
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        total_tokens=usage.total_tokens,
                        status="success",
                    )
                )
            except JobCancelledError:
                raise
            except Exception as exc:
                safe = sanitize_secrets(str(exc), (api_key,))
                self.cost_tracker.record_usage(
                    ApiUsageRecord(
                        provider="gemini",
                        model_name=target_model,
                        status="error",
                        error_message=safe[:500],
                    )
                )
                raise InferenceError(f"Gemini reference understanding failed: {safe}") from exc

            knowledge = CachedReferenceKnowledge(
                project_id=project_id,
                dataset_id=dataset_id,
                model_name=cache_model_key,
                reference_fingerprint=fingerprint,
                reference_count=len(ref_images),
                classes=cleaned_classes,
                analysis=parsed,
                from_cache=False,
                usage=usage,
            )
            return self.save_cache(knowledge)

        api_key = self.settings_manager.get_api_key()
        if not api_key:
            raise InferenceError(
                "OpenAI API key is not configured. Place your key in gpt-api-key.txt or save it in Settings."
            )

        gpt_cfg = self.settings_manager.load()
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt_text}]
        for sheet in sheets:
            content.append(
                {
                    "type": "input_image",
                    "image_url": encode_image_bgr_to_data_url(sheet, quality=90),
                    "detail": "high" if gpt_cfg.detail_level == "auto" else gpt_cfg.detail_level,
                }
            )

        client = self._create_openai_client(api_key, float(gpt_cfg.request_timeout_sec))
        try:
            response = client.responses.parse(
                model=target_model,
                instructions=instructions,
                input=[{"role": "user", "content": content}],
                text_format=ReferenceAnalysisResponse,
                timeout=float(gpt_cfg.request_timeout_sec),
            )
            parsed = getattr(response, "output_parsed", None)
            if parsed is None:
                raw_text = str(getattr(response, "output_text", "") or "").strip()
                if not raw_text:
                    raise InferenceError("GPT Reference Analyzer returned an empty structured response.")
                parsed = ReferenceAnalysisResponse.model_validate_json(raw_text)
            usage = extract_token_usage(response)
            self.cost_tracker.record_usage(
                ApiUsageRecord(
                    provider="openai",
                    model_name=target_model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    status="success",
                )
            )
        except JobCancelledError:
            raise
        except Exception as exc:
            safe = sanitize_secrets(str(exc), (api_key,))
            self.cost_tracker.record_usage(
                ApiUsageRecord(
                    provider="openai",
                    model_name=target_model,
                    status="error",
                    error_message=safe[:500],
                )
            )
            raise InferenceError(f"GPT reference understanding failed: {safe}") from exc

        knowledge = CachedReferenceKnowledge(
            project_id=project_id,
            dataset_id=dataset_id,
            model_name=target_model,
            reference_fingerprint=fingerprint,
            reference_count=len(ref_images),
            classes=cleaned_classes,
            analysis=parsed,
            from_cache=False,
            usage=usage,
        )
        return self.save_cache(knowledge)
