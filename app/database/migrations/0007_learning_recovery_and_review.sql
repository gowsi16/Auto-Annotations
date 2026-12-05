ALTER TABLE learning_stage_attempts ADD COLUMN owner_pid INTEGER;
ALTER TABLE learning_stage_attempts ADD COLUMN owner_started REAL;

CREATE TABLE image_review_decisions (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    decision TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'human',
    created_at TEXT NOT NULL
);

CREATE INDEX image_review_decision_history ON image_review_decisions(image_id, created_at);
