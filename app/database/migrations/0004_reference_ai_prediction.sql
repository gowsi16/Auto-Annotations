-- Migration 0004: Cached reference visual understanding for GPT + SAM + YOLO Reference-Based Prediction

CREATE TABLE IF NOT EXISTS reference_knowledge_cache (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    reference_fingerprint TEXT NOT NULL,
    reference_count INTEGER NOT NULL DEFAULT 0,
    classes_json TEXT NOT NULL DEFAULT '[]',
    knowledge_json TEXT NOT NULL DEFAULT '{}',
    token_usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, dataset_id, reference_fingerprint, model_name),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ref_knowledge_lookup
    ON reference_knowledge_cache(project_id, dataset_id, model_name, updated_at DESC);
