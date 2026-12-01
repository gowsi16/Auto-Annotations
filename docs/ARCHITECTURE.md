# AUTO-ANNOTATIONS Architecture

## 1. Architectural Pattern

`AUTO-ANNOTATIONS` uses a **5-layer modular monolith** designed for maintainability, testability, strict memory bounds (8 GB RAM workstations), and zero circular imports:

1. **Presentation Layer (`app/ui/`)**: PySide6 Dark Industrial desktop interface. Communicates exclusively with Application services and launches long-running tasks via `QThreadPool` workers. Never performs blocking I/O or inference on the UI thread.
2. **Application Layer (`app/modules/project_manager`, `class_manager`, `review_engine`, `export_engine`, `training_engine`)**: Orchestrates workflows, enforces domain rules (e.g., AI-generated annotations are never auto-approved; exports default to human-approved/corrected annotations only), and records audit history.
3. **AI Engine (`app/modules/model_registry`, `model_adapters`, `inference_engine`, `post_processor`, `refinement_engine`, `annotation_engine`)**: Hardware-adaptive model adapters normalizing all predictions into `NormalizedAnnotation`, single-active-model memory lifecycle (`load -> predict -> unload`), configurable confidence/NMS/duplicate filtering, SAM2/MobileSAM refinement, and checkpointed batch pipelines.
4. **Data Engine (`app/modules/dataset_manager`, `dataset_inspector`, `app/formats/`)**: Non-destructive ingestion (images, `.mp4` videos, ZIPs, existing YOLO datasets), integrity & duplicate inspection, deterministic splitting, augmentation, and lossless format adapters (YOLO Detection, YOLO Segmentation, COCO JSON, Pascal VOC XML).
5. **Infrastructure Layer (`app/core/`, `app/database/`, `app/workers/`, `app/modules/hardware_manager/`)**: Thread-safe SQLite WAL database with versioned migrations and UUID repositories, structured rotating logs, configurable external storage root, hardware telemetry, and cooperative pause/resume/cancel worker tokens.

## 2. Database Entities (SQLite + UUID)

All 12 core entities plus job-item checkpointing use UUID v4 primary keys, explicit foreign keys, and indexed lookup columns:

- `projects`, `datasets`, `images`, `classes`
- `models`, `pipelines`, `annotation_jobs`, `job_items`
- `annotations`, `review_actions`
- `training_runs`, `exports`, `settings`

Large image and segmentation mask artifacts are stored on disk under the user-configured storage directory; SQLite stores normalized metadata, coordinates, polygons, and relative/disk references.

## 3. Universal Model Lifecycle & Memory Policy

Every adapter implements `BaseModelAdapter`:
`load()` -> `configure()` -> `capabilities()` -> `validate_compatibility()` -> `predict()` -> `normalize_output()` -> `unload()`.

To protect 8 GB RAM laptops, `InferenceEngine` enforces an active-model slot policy, frees intermediate tensors, runs `gc.collect()` on unload, and streams batches with SQLite checkpointing so interrupted jobs recover safely without duplicating completed predictions.
