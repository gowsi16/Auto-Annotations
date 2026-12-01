-- Migration 0003: Support GPT Vision provenance separation and API token usage tracking

ALTER TABLE annotations ADD COLUMN provider_type TEXT NOT NULL DEFAULT 'manual';

CREATE TABLE IF NOT EXISTS api_usage_logs (
    id TEXT PRIMARY KEY,
    job_id TEXT,
    model_id TEXT,
    provider TEXT NOT NULL DEFAULT 'openai',
    model_name TEXT NOT NULL,
    image_id TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES annotation_jobs(id) ON DELETE SET NULL,
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_annotations_provider_type
    ON annotations(project_id, provider_type, review_status, is_deleted);

CREATE INDEX IF NOT EXISTS idx_api_usage_job
    ON api_usage_logs(job_id, created_at);
