-- Migration 0002: Support Manual Reference Images and Verified Ground Truth separation

ALTER TABLE images ADD COLUMN is_reference INTEGER NOT NULL DEFAULT 0;
ALTER TABLE images ADD COLUMN is_verified_ground_truth INTEGER NOT NULL DEFAULT 0;

ALTER TABLE annotations ADD COLUMN is_ground_truth INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_images_dataset_reference
    ON images(dataset_id, is_reference, is_verified_ground_truth);

CREATE INDEX IF NOT EXISTS idx_annotations_ground_truth
    ON annotations(project_id, is_ground_truth, is_deleted);
