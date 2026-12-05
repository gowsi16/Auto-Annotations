CREATE TABLE learning_pipelines (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE learning_stage_attempts (
    id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES learning_pipelines(id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL CHECK(round_number >= 1),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    result_json TEXT NOT NULL DEFAULT '{}',
    progress TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX learning_stage_history
    ON learning_stage_attempts(pipeline_id, round_number, stage, started_at);

CREATE UNIQUE INDEX learning_pipeline_single_worker
    ON learning_stage_attempts(pipeline_id)
    WHERE status IN ('QUEUED', 'RUNNING', 'PAUSED');
