-- Migration 0005: Explicit v2.0 dataset roles (reference vs target) and reference_dataset_id job linking

ALTER TABLE datasets ADD COLUMN role TEXT NOT NULL DEFAULT 'target';
ALTER TABLE annotation_jobs ADD COLUMN reference_dataset_id TEXT;

-- Preserve existing datasets without altering records: backfill reference role where applicable
UPDATE datasets
SET role = 'reference'
WHERE source_type = 'reference_annotated'
   OR EXISTS (
       SELECT 1 FROM images i
       WHERE i.dataset_id = datasets.id AND i.is_reference = 1
   );

CREATE INDEX IF NOT EXISTS idx_datasets_role
    ON datasets(project_id, role, created_at DESC);
