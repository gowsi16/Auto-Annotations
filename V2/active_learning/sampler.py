"""Active Learning sampling engine for Auto-Annotations V2."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from math import log2
from pathlib import Path
import random
from typing import Any

from config.settings import V2Config
from core.database import V2Database
from core.geometry import compute_iou
from core.image_io import atomic_write_json
from core.types import AnnotationRecord, ImageRecord, ImageStatus, ReviewStatus, new_uuid, utc_now_iso
from dataset.importer import DatasetManager
from training.seed_preparer import load_annotations_by_image


@dataclass(slots=True)
class SamplingWeights:
    least_confidence: float = 0.25
    margin: float = 0.15
    entropy: float = 0.15
    mask_quality: float = 0.20
    disagreement: float = 0.10
    class_imbalance: float = 0.10
    diversity: float = 0.05

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(slots=True)
class RankedSample:
    image_id: str
    file_name: str
    priority_score: float
    factor_scores: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    annotation_count: int = 0
    model_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ActiveLearningQueue:
    run_id: str
    project_id: str
    dataset_id: str
    round_number: int
    mode: str
    model_version: str
    ranked_samples: list[RankedSample]
    report_path: str


class ActiveLearningEngine:
    """Ranks unreviewed target images using uncertainty, mask quality, imbalance, and diversity."""

    STRATEGIES = (
        "weighted_composite",
        "least_confidence",
        "margin",
        "entropy",
        "mask_quality",
        "disagreement",
        "class_imbalance",
        "diversity",
        "random",
    )

    def __init__(self, db: V2Database, config: V2Config) -> None:
        self.db = db
        self.config = config
        self.datasets = DatasetManager(db, config)

    def select_batch(
        self,
        *,
        project_id: str,
        target_dataset_id: str,
        round_number: int = 1,
        batch_size: int = 25,
        mode: str = "weighted_composite",
        weights: SamplingWeights | None = None,
        model_version: str = "1.0",
        seed: int = 42,
    ) -> ActiveLearningQueue:
        if mode not in self.STRATEGIES:
            raise ValueError(f"Unknown active learning strategy '{mode}'.")
        w = weights or SamplingWeights()
        images = self.datasets.list_images(target_dataset_id, include_corrupt=False)
        candidates = [
            im for im in images
            if im.annotation_status not in {ImageStatus.APPROVED.value, ImageStatus.CORRECTED.value, ImageStatus.REJECTED.value}
        ]
        anns_by_img = load_annotations_by_image(self.db, [im.id for im in candidates])
        trusted_counts = self._trusted_class_counts(project_id)

        if mode == "random":
            rng = random.Random(seed)
            shuffled = list(candidates)
            rng.shuffle(shuffled)
            selected = [
                RankedSample(
                    image_id=im.id,
                    file_name=im.file_name,
                    priority_score=round(1.0 - (idx / max(1, len(shuffled))), 4),
                    factor_scores={"random": 1.0},
                    reasons=["Random baseline sampling"],
                    annotation_count=len(anns_by_img.get(im.id, [])),
                    model_version=model_version,
                )
                for idx, im in enumerate(shuffled[:batch_size])
            ]
        else:
            scored_pool = [
                self._score_image(im, anns_by_img.get(im.id, []), trusted_counts, model_version)
                for im in candidates
            ]
            selected = self._rank_and_select(scored_pool, candidates, batch_size, mode, w)

        run_id = new_uuid()
        report_path = self.config.reports_dir / f"active_learning_r{round_number}_{run_id[:8]}.json"
        payload = {
            "run_id": run_id,
            "project_id": project_id,
            "dataset_id": target_dataset_id,
            "round_number": round_number,
            "mode": mode,
            "model_version": model_version,
            "weights": w.to_dict(),
            "selected": [s.to_dict() for s in selected],
        }
        atomic_write_json(report_path, payload)
        now = utc_now_iso()
        self.db.execute(
            """
            INSERT INTO active_learning_runs (
                id, project_id, dataset_id, round_number, model_version,
                weights_json, ranked_items_json, report_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, project_id, target_dataset_id, round_number, model_version,
                json.dumps(w.to_dict()), json.dumps([s.to_dict() for s in selected]),
                str(report_path), now,
            ),
        )
        self.db.execute(
            "INSERT INTO reports (id, project_id, report_type, file_path, summary_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new_uuid(), project_id, "active_learning", str(report_path), json.dumps({"selected_count": len(selected), "mode": mode}), now),
        )
        return ActiveLearningQueue(
            run_id=run_id,
            project_id=project_id,
            dataset_id=target_dataset_id,
            round_number=round_number,
            mode=mode,
            model_version=model_version,
            ranked_samples=selected,
            report_path=str(report_path),
        )

    def _trusted_class_counts(self, project_id: str) -> Counter[str]:
        rows = self.db.query_all(
            """
            SELECT class_name FROM annotations
            WHERE project_id = ? AND is_deleted = 0
              AND (review_status IN (?, ?) OR is_ground_truth = 1)
            """,
            (project_id, ReviewStatus.APPROVED.value, ReviewStatus.CORRECTED.value),
        )
        return Counter(str(r["class_name"]) for r in rows if r["class_name"])

    def _score_image(
        self,
        im: ImageRecord,
        anns: list[AnnotationRecord],
        trusted_counts: Counter[str],
        model_version: str,
    ) -> tuple[ImageRecord, dict[str, float], list[str], int]:
        active = [a for a in anns if not a.is_deleted and a.review_status == ReviewStatus.PENDING.value]
        reasons: list[str] = []
        if not active:
            reasons.append("No-detection / unannotated candidate requires inspection")
            factors = {
                "least_confidence": 0.90,
                "margin": 0.85,
                "entropy": 0.80,
                "mask_quality": 0.75,
                "disagreement": 0.0,
                "class_imbalance": 0.50,
            }
            return im, factors, reasons, 0

        probs = [max(1e-4, min(1.0 - 1e-4, float(a.confidence))) for a in active]
        least_conf = max(1.0 - p for p in probs)
        margin = max(1.0 - abs(p - 0.5) * 2.0 for p in probs)
        entropy = max(-p * log2(p) - (1.0 - p) * log2(1.0 - p) for p in probs)

        # Mask quality penalty: checks SAM fallback, quality_metrics, and missing polygons
        mask_penalties: list[float] = []
        disagreements: list[float] = []
        for a in active:
            qm = a.metadata.get("quality_metrics") or {}
            q_score = float(qm.get("quality_score", 1.0 if a.polygon else 0.0))
            penalty = 1.0 - q_score
            if a.metadata.get("sam_accepted") is False and a.metadata.get("sam_model"):
                penalty = max(penalty, 0.75)
                reasons.append(f"SAM fallback triggered on '{a.class_name}'")
            mask_penalties.append(min(1.0, max(0.0, penalty)))

            ym_iou = a.metadata.get("yolo_sam_mask_iou")
            if ym_iou is not None:
                disagreements.append(max(0.0, 1.0 - float(ym_iou)))

        # Cross-class spatial overlap disagreement
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                if active[i].bbox and active[j].bbox and active[i].class_name != active[j].class_name:
                    disagreements.append(compute_iou(active[i].bbox, active[j].bbox))

        mask_quality = max(mask_penalties, default=0.0)
        disagreement = max(disagreements, default=0.0)
        class_imbalance = max((1.0 / float(1 + trusted_counts[a.class_name]) for a in active), default=0.0)

        if least_conf >= 0.45:
            reasons.append(f"Low detection confidence (min={1.0 - least_conf:.2f})")
        if mask_quality >= 0.45:
            reasons.append(f"Low segmentation mask quality (score={1.0 - mask_quality:.2f})")
        if disagreement >= 0.35:
            reasons.append(f"Model/class disagreement (score={disagreement:.2f})")
        if class_imbalance >= 0.50:
            reasons.append("Rare / underrepresented project class")
        if not reasons:
            reasons.append("Standard uncertainty ranking")

        factors = {
            "least_confidence": round(least_conf, 4),
            "margin": round(margin, 4),
            "entropy": round(entropy, 4),
            "mask_quality": round(mask_quality, 4),
            "disagreement": round(disagreement, 4),
            "class_imbalance": round(class_imbalance, 4),
        }
        return im, factors, reasons, len(active)

    def _rank_and_select(
        self,
        pool: list[tuple[ImageRecord, dict[str, float], list[str], int]],
        _candidates: list[ImageRecord],
        batch_size: int,
        mode: str,
        w: SamplingWeights,
    ) -> list[RankedSample]:
        if mode == "diversity":
            remaining = list(pool)
            chosen_hashes: list[int] = []
            out: list[RankedSample] = []
            while remaining and len(out) < batch_size:
                def div_score(item: tuple[ImageRecord, dict[str, float], list[str], int]) -> float:
                    im, factors, _, _ = item
                    if not im.dhash or not chosen_hashes:
                        return factors["least_confidence"]
                    val = int(im.dhash, 16)
                    return min((val ^ prev).bit_count() / 64.0 for prev in chosen_hashes)

                best = max(remaining, key=div_score)
                remaining.remove(best)
                d_val = round(div_score(best), 4)
                im, factors, reasons, cnt = best
                factors_copy = dict(factors)
                factors_copy["diversity"] = d_val
                if im.dhash:
                    chosen_hashes.append(int(im.dhash, 16))
                out.append(
                    RankedSample(
                        image_id=im.id,
                        file_name=im.file_name,
                        priority_score=d_val,
                        factor_scores=factors_copy,
                        reasons=reasons + [f"Visual diversity distance={d_val:.2f}"],
                        annotation_count=cnt,
                        model_version="",
                    )
                )
            return out

        scored: list[RankedSample] = []
        seen_hashes: list[int] = []
        for im, factors, reasons, cnt in pool:
            if im.dhash:
                val = int(im.dhash, 16)
                div = 1.0 if not seen_hashes else min((val ^ prev).bit_count() / 64.0 for prev in seen_hashes)
                seen_hashes.append(val)
            else:
                div = 0.5
            factors_full = dict(factors)
            factors_full["diversity"] = round(div, 4)

            if mode == "weighted_composite":
                total_w = max(
                    1e-6,
                    w.least_confidence + w.margin + w.entropy + w.mask_quality + w.disagreement + w.class_imbalance + w.diversity,
                )
                score = (
                    w.least_confidence * factors_full["least_confidence"]
                    + w.margin * factors_full["margin"]
                    + w.entropy * factors_full["entropy"]
                    + w.mask_quality * factors_full["mask_quality"]
                    + w.disagreement * factors_full["disagreement"]
                    + w.class_imbalance * factors_full["class_imbalance"]
                    + w.diversity * factors_full["diversity"]
                ) / total_w
            else:
                score = factors_full[mode]

            scored.append(
                RankedSample(
                    image_id=im.id,
                    file_name=im.file_name,
                    priority_score=round(float(score), 4),
                    factor_scores=factors_full,
                    reasons=reasons,
                    annotation_count=cnt,
                    model_version="",
                )
            )

        scored.sort(key=lambda s: (-s.priority_score, s.file_name))
        return scored[:batch_size]
