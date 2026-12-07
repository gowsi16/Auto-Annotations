# AUTO-ANNOTATIONS V2 — YOLO + SAM + Active Learning

An independent, fully local computer-vision auto-annotation desktop application built strictly with **Ultralytics YOLO**, **SAM2 / MobileSAM**, and multi-signal **Active Learning**.

> **Complete V1 / V2 Isolation:** V2 runs with zero LLM/VLM or cloud API dependencies (no Qwen, Ollama, Gemini, or OpenAI) and keeps its own entry point, configuration, SQLite database, project runs, reports, and exports separate from V1.

---

## V1 vs V2 Summary

| Area | V1 (`main.py` / `app/`) | V2 (`V2/main.py` / `V2/`) |
| --- | --- | --- |
| **AI Engines** | YOLO + SAM + ONNX + Custom PyTorch + local Ollama Qwen2.5-VL | **YOLO + SAM2 / MobileSAM** `.pt` checkpoints only |
| **Auto-Annotation** | `CombinedPredictionEngine` (`Qwen + YOLO + SAM` or `YOLO + SAM`) | 3-layer `AnnotationIntelligenceEngine` (raw YOLO -> quality-gated SAM + fallback -> confidence tiering) |
| **Ingestion** | Images (`.jpg`, `.jpeg`, `.png`, `.bmp`), ZIPs, YOLO, `.mp4` videos | Images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`), ZIPs, YOLO datasets |
| **Active Learning** | 6 single-strategy modes in `LearningPipeline` | 9 modes including `weighted_composite` (7 configurable `SamplingWeights`) |
| **UI & Review** | 7 primary tabs + 9 `Advanced Settings` sub-pages | Linear 11-page pipeline + `ReviewStudioPage` with **SAM Point Assist** |
| **Export Formats** | YOLO Detection/Seg, COCO JSON, Pascal VOC XML | Strict YOLO Detection/Seg (`exports/final_dataset/`) + `DatasetValidator` |

See the full side-by-side comparison in [README.md](../README.md#v1-vs-v2-comparison).

---

## Key Capabilities

- **Local-Only YOLO + SAM Stack**
  - Discovers and validates local `.pt` checkpoints for **YOLO Detection** (`yolo_detection`), **YOLO Segmentation** (`yolo_segmentation`), **SAM2 / SAM2.1** (`sam2`), and **MobileSAM** (`mobile_sam`).
  - Automatically scans `V2/models/` and optionally reads sibling `../models/` checkpoints without modifying V1 storage.
- **Non-Destructive Dataset Intelligence**
  - Imports image folders, ZIP archives, and existing YOLO detection/segmentation datasets (`data.yaml` / `dataset.yaml` / `labels/`).
  - Enforces strict role separation between **Reference** (ground truth) and **Target** (unannotated pool) datasets.
  - Supports `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, and `.tiff` with EXIF-safe orientation probing, SHA-256 and 64-bit dHash fingerprinting, thumbnail generation, corrupt-file isolation, duplicate/near-duplicate detection, and split-leakage reporting.
- **3-Layer Annotation Intelligence Pipeline**
  - **Layer 1 (YOLO Proposals):** Runs batch YOLO detection/segmentation with project class filtering and duplicate box suppression, storing raw predictions in `raw_yolo_predictions`.
  - **Layer 2 (SAM Mask Refinement + Fallback):** Refines proposals with SAM2/MobileSAM (`sam_proposals`) under configurable quality gates (`sam_min_area_px`, `sam_min_box_iou`, `sam_min_mask_iou`, `min_quality_score`), falling back to YOLO geometry if SAM degrades or fails.
  - **Layer 3 (Validation & Tiering):** Clips and validates geometry, saves binary mask PNGs, and routes images into `High`, `Medium`, `Low / Suspicious`, and `No-Detection` queues without mixing unverified AI predictions into approved ground truth.
- **Leakage-Free Seed Prep, Two-Round Training & Frozen Comparison**
  - Clusters exact duplicates, dHash near-duplicates, augmentation stems, and lineage siblings into unified train/val splits before building immutable dataset versions.
  - Computes a SHA-256 `validation_digest` on the Round 1 validation set and evaluates Round 2 retraining (with reviewed human corrections) against the identical frozen validation split, preserving whichever round scores higher (`seg_mAP50-95` / `mAP50-95`).
- **Multi-Signal Active Learning**
  - Ranks unreviewed target images across 9 selectable strategies (`weighted_composite`, `least_confidence`, `margin`, `entropy`, `mask_quality`, `disagreement`, `class_imbalance`, `diversity`, `random`) and prioritizes them in Review Studio.
- **Interactive Human Review Studio**
  - `QGraphicsView` studio with zoom/pan, mask overlay toggle, draggable polygon vertex editing, freehand polygon drawing, box drawing (with SAM mask refinement when available), single-click **SAM Point Assist**, class reclassification, approve/reject/delete, bulk image approval, negative empty-image confirmation, and persistent `annotation_history` audit logging.
- **Resumable Final Auto-Annotation & Validated YOLO Export**
  - Processes remaining eligible target images with per-job JSON checkpoints (`projects/<project_id>/jobs/final_<id>.checkpoint.json`) and SQLite `job_items` state for pause/cancel/resume recovery.
  - Exports approved/corrected ground truth to `exports/final_dataset/` and validates class IDs, polygon geometry, coordinate bounds, missing/orphan labels, duplicate annotations, and train/val/test leakage.

---

## Architecture & Directory Structure

```text
V2/
├── main.py                  # Independent V2 entry point (--data-dir, --smoke-test)
├── app.py                   # V2ApplicationContext wiring services, signals & thread pool
├── config/
│   ├── default_config.json  # Default inference, SAM gating, tiering & memory settings
│   └── settings.py          # ConfigManager, V2Config & isolated workspace resolution
├── core/                    # Types, geometry/mask ops, EXIF-safe IO, SQLite DB, workers
├── dataset/                 # Folder/ZIP/YOLO importer, duplicate grouping, quality inspector
├── engines/
│   ├── registry.py          # Local-only .pt checkpoint classifier & SQLite model registry
│   ├── yolo/                # Ultralytics YOLO detection & segmentation engine
│   └── sam/                 # SAM2 / SAM2.1 / MobileSAM promptable refinement engine
├── annotation/              # 3-layer AnnotationIntelligenceEngine & resumable FinalAutoAnnotator
├── training/                # Leakage-free SeedDatasetPreparer, YoloTrainer & Round 2 retrainer
├── active_learning/         # Multi-signal ActiveLearningEngine & batch sampler
├── review/                  # ReviewService state transitions & annotation audit trail
├── evaluation/              # Frozen-val RoundComparator & DatasetValidator
├── export/                  # Approved ground-truth YoloDatasetExporter
├── ui/                      # 11-page PySide6 Dark Industrial desktop workspace & ReviewCanvasView
├── models/                  # V2 local .pt checkpoints (also reads sibling ../models/ read-only)
├── projects/                # Per-project round datasets, YOLO training runs & job checkpoints
├── reports/                 # Dataset inspection, active learning & round comparison reports
├── exports/                 # Final validated YOLO dataset output (exports/final_dataset/)
└── tests/                   # Independent V2 unit, integration & UI tests (phases 2–12)
```

---

## Prerequisites & Installation

- **Python:** 3.12
- **Dependencies:** Listed in [`V2/requirements.txt`](requirements.txt) (`PySide6`, `opencv-python`, `numpy`, `Pillow`, `PyYAML`, `psutil`, `torch`, `torchvision`, `ultralytics`, `pydantic`, `pytest`, `pytest-qt`).

Using the repository virtual environment (or creating one with `uv` / `venv`):

```powershell
# From the repository root
uv venv .venv --python 3.12
.\.venv\Scripts\activate
uv pip install -r V2\requirements.txt
```

### Local Model Checkpoints

Place your local `.pt` weights in `V2\models\` (or the repository-level `models\` folder, which V2 discovers read-only), or register them at runtime from **3. Model Manager**:

- **YOLO Detection / Segmentation:** e.g., `yolo11n.pt`, `yolo11s.pt`, `yolo11n-seg.pt`, `yolo11s-seg.pt`
- **SAM2 / MobileSAM:** checkpoints with `sam2`, `mobile_sam`, `mobilesam`, or `sam_` in the filename (e.g., `sam2.1_hiera_tiny.pt`, `sam2.1_hiera_small.pt`)

> Note: `.pt`, `.pth`, and `.onnx` weight files are excluded from git via `.gitignore`.

---

## Launching V2

From the repository root:

```powershell
.\.venv\Scripts\python.exe V2\main.py
```

Or from inside `V2\`:

```powershell
python main.py
```

### CLI Options & Environment Variables

| Option / Variable | Description |
| --- | --- |
| `--data-dir <PATH>` | Override the isolated V2 writable workspace root (`data/`, `projects/`, `reports/`, `exports/`, `models/`). |
| `--smoke-test` | Launch `V2MainWindow`, visit all 11 navigation pages, and exit cleanly. |
| `AUTO_ANNOTATIONS_V2_DATA_DIR` | Environment variable to override the default V2 workspace root when `--data-dir` is not passed. |

Example with an external workspace directory:

```powershell
.\.venv\Scripts\python.exe V2\main.py --data-dir D:\AutoAnnotationsV2Data
```

---

## 11-Page Desktop Workflow

| Page | Purpose |
| --- | --- |
| **1. Dashboard** | Create/select projects (`segmentation` or `detection`), manage class definitions, monitor counts & active checkpoint, and jump to any pipeline stage. |
| **2. Dataset Manager** | Import folders, ZIPs, or YOLO datasets as `reference` or `target`; run inspection for corrupt files, duplicates, class distribution, and split leakage. |
| **3. Model Manager** | Scan `V2/models/` and sibling `../models/`, or manually register local `.pt` YOLO and SAM checkpoints. |
| **4. Annotation Engine** | Run 3-layer YOLO + SAM auto-annotation with confidence/IoU/imgsz controls and inspect High/Medium/Low/No-Detection queue counts. |
| **5. Seed Preparation** | Build an immutable, leakage-checked Round 1 YOLO train/val dataset version from reference/approved ground truth with a frozen `validation_digest`. |
| **6. Training** | Train **Round 1 (Seed)**, or run **Round 2 & Compare** to fine-tune with reviewed corrections and compare against Round 1 on the frozen validation split. |
| **7. Active Learning** | Rank unreviewed target images by uncertainty, mask quality, disagreement, class imbalance, and diversity, then open the ranked queue in Review Studio. |
| **8. Review Studio** | Inspect overlays, edit polygon vertices, draw polygons/boxes, trigger **SAM Point Assist**, reclassify, approve/reject, confirm empty negatives, and view audit history. |
| **9. Final Auto-Annotate** | Run or resume checkpointed YOLO + SAM batch annotation across remaining eligible target images. |
| **10. Validation & Reports** | Export trusted (`approved` / `corrected`) annotations to `exports/final_dataset/` and run integrity + leakage validation. |
| **11. Settings** | Configure compute device (`auto`, `cpu`, `cuda:0`), YOLO `imgsz`, batch size, confidence thresholds, SAM box IoU gate, no-detection policy, auto-approve, and post-job RAM unloading. |

---

## Default Configuration & Storage Layout

Defaults live in [`V2/config/default_config.json`](config/default_config.json) and user overrides persist to `<workspace_root>/data/v2_settings.json`:

- **Inference & Device:** `default_device: "auto"`, `default_imgsz: 640`, `sam_imgsz: 1024`, `default_confidence: 0.25`, `default_iou: 0.45`, `batch_size: 4`, `unload_after_job: true`
- **Confidence & Review Policy:** `high_confidence_threshold: 0.85`, `medium_confidence_threshold: 0.45`, `auto_approve_high_confidence: false`, `no_detection_policy: "queue_for_inspection"`
- **SAM Quality Gating & Geometry:** `sam_min_box_iou: 0.30`, `sam_min_mask_iou: 0.35`, `sam_min_area_px: 16.0`, `polygon_simplify_epsilon: 1.5`, `duplicate_iou_threshold: 0.85`

Runtime workspace artifacts are stored under `<workspace_root>` (defaults to `V2/`):

- `data/v2_annotations.sqlite3` — V2 SQLite database (projects, classes, datasets, images, raw YOLO predictions, SAM proposals, annotations, review history, training rounds, active learning runs, jobs, exports, reports)
- `data/datasets/`, `data/thumbnails/`, `data/masks/`, `data/logs/` — Extracted datasets, cached thumbnails, saved mask PNGs, and logs
- `projects/<project_id>/` — Prepared round datasets (`round_1_*`, `round_2_*`), training runs, evaluations, and final annotation job checkpoints
- `reports/` — Dataset inspection (`JSON`/`CSV`/`TXT`), active learning, and round comparison reports
- `exports/final_dataset/` — Final validated YOLO dataset (`images/{train,val}`, `labels/{train,val}`, `classes.txt`, `data.yaml`, `reports/`)

---

## Running Tests

Run the independent V2 test suite (`V2/tests/test_phase2_core.py` through `V2/tests/test_phase12_ui_and_e2e.py`):

```powershell
$env:QT_QPA_PLATFORM="offscreen"
.\.venv\Scripts\python.exe -m pytest V2\tests -c V2\pytest.ini
```

Run the UI 11-page smoke test:

```powershell
$env:QT_QPA_PLATFORM="offscreen"
.\.venv\Scripts\python.exe V2\main.py --smoke-test
```
