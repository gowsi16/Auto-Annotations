"""API token usage logging and honest pre-batch cost confirmation summary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.database.connection import DatabaseManager
from app.database.models import ApiUsageRecord


@dataclass(slots=True)
class BatchCostEstimate:
    """Pre-batch API notice and honest cost estimation state."""

    image_count: int
    model_name: str
    detail_level: str
    chargeable_notice: str
    pricing_available: bool
    estimated_cost_usd: float | None
    estimate_note: str


class GptCostTracker:
    """Tracks OpenAI Responses API token usage in SQLite (`api_usage_logs`)."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def estimate_batch_usage(
        image_count: int,
        model_name: str,
        detail_level: str = "auto",
        known_per_image_usd: float | None = None,
    ) -> BatchCostEstimate:
        """Prepare pre-batch confirmation metadata without inventing unavailable pricing."""
        chargeable_notice = (
            f"This job will send up to {image_count} image(s) to OpenAI Responses API "
            f"(model='{model_name}', detail='{detail_level}'). API requests may incur usage charges "
            "on your OpenAI account."
        )
        if known_per_image_usd is not None and known_per_image_usd >= 0.0:
            est = round(float(image_count) * float(known_per_image_usd), 4)
            return BatchCostEstimate(
                image_count=image_count,
                model_name=model_name,
                detail_level=detail_level,
                chargeable_notice=chargeable_notice,
                pricing_available=True,
                estimated_cost_usd=est,
                estimate_note=f"Estimated API cost from supplied rate: ${est:.4f} USD.",
            )

        return BatchCostEstimate(
            image_count=image_count,
            model_name=model_name,
            detail_level=detail_level,
            chargeable_notice=chargeable_notice,
            pricing_available=False,
            estimated_cost_usd=None,
            estimate_note=(
                "Reliable dollar cost estimate unavailable locally: output token counts and live "
                "per-model pricing vary by account and image resolution. Exact token counts "
                "returned by the API will be recorded during execution."
            ),
        )

    def record_usage(self, record: ApiUsageRecord) -> ApiUsageRecord:
        """Persist a single API call's token and status telemetry into `api_usage_logs`."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO api_usage_logs (
                    id, job_id, model_id, provider, model_name, image_id,
                    input_tokens, output_tokens, total_tokens, estimated_cost_usd,
                    status, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.id,
                    record.job_id,
                    record.model_id,
                    record.provider,
                    record.model_name,
                    record.image_id,
                    int(record.input_tokens),
                    int(record.output_tokens),
                    int(record.total_tokens),
                    record.estimated_cost_usd,
                    record.status,
                    record.error_message[:500],
                    record.created_at,
                ),
            )
        return record

    def get_job_totals(self, job_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            """
            SELECT
                COUNT(*) AS requests,
                COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS failed_requests,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                SUM(estimated_cost_usd) AS estimated_cost_usd
            FROM api_usage_logs
            WHERE job_id = ?;
            """,
            (job_id,),
        )
        return self._row_to_totals(row)

    def get_overall_totals(self) -> dict[str, Any]:
        row = self.db.query_one(
            """
            SELECT
                COUNT(*) AS requests,
                COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0) AS failed_requests,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                SUM(estimated_cost_usd) AS estimated_cost_usd
            FROM api_usage_logs;
            """
        )
        return self._row_to_totals(row)

    def list_recent(self, limit: int = 50) -> list[ApiUsageRecord]:
        rows = self.db.query_all(
            "SELECT * FROM api_usage_logs ORDER BY created_at DESC LIMIT ?;",
            (limit,),
        )
        return [ApiUsageRecord.from_row(r) for r in rows]

    @staticmethod
    def _row_to_totals(row: Any) -> dict[str, Any]:
        if not row:
            return {
                "requests": 0,
                "succeeded_requests": 0,
                "failed_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": None,
            }
        est = row["estimated_cost_usd"]
        return {
            "requests": int(row["requests"] or 0),
            "succeeded_requests": int(row["succeeded_requests"] or 0),
            "failed_requests": int(row["failed_requests"] or 0),
            "input_tokens": int(row["input_tokens"] or 0),
            "output_tokens": int(row["output_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
            "estimated_cost_usd": float(est) if est is not None else None,
        }
