# AUTO-ANNOTATIONS — Universal AI-Powered Annotation Platform

A modular desktop application built with Python 3.12, PySide6, SQLite, OpenCV, PyTorch, Ultralytics YOLO, SAM2/MobileSAM, local Qwen vision-language models (default `qwen2.5vl:3b`) through Ollama for unified two-dataset AI auto-annotation, human review, multi-format export, and YOLO training preparation.

> **Looking for Auto-Annotations V2?** See [V2/README.md](V2/README.md) for the independent local **YOLO + SAM + Active Learning** platform (zero LLM/cloud dependencies).

## V1 vs V2 Comparison

This repository hosts two completely independent platforms: **V1** (root `main.py` + `app/`) and **V2** (`V2/main.py` + `V2/`). V2 runs with its own SQLite database, config, project storage, and UI without modifying V1.

| Feature / Area | V1 (`main.py` + `app/`) | V2 (`V2/main.py` + `V2/`) |
| --- | --- | --- |
| **Core Stack** | Hybrid Vision + CV: Ultralytics YOLO, SAM2/MobileSAM, ONNX, Custom PyTorch, and local Ollama Qwen2.5-VL (`qwen2.5vl:3b`, with retired cloud provider stubs restricted to Ollama at runtime) | Strictly local CV: **Ultralytics YOLO + SAM2 / MobileSAM + Active Learning** only (zero Qwen, Ollama, Gemini, OpenAI, or cloud LLM dependencies) |
| **Entry Point & Storage** | `main.py` (`--data-dir`, `--smoke-test`), `AUTO_ANNOTATIONS_DATA_DIR`, `data/auto_annotations.sqlite3` | `V2/main.py` (`--data-dir`, `--smoke-test`), `AUTO_ANNOTATIONS_V2_DATA_DIR`, `V2/data/v2_annotations.sqlite3` |
| **Supported Models** | YOLO (detect/segment), SAM2, MobileSAM, ONNX (`onnxruntime`), Custom PyTorch, Ollama Qwen2.5-VL | Local `.pt` checkpoints only: `yolo_detection`, `yolo_segmentation`, `sam2`, `mobile_sam` (`V2/models/` + read-only `../models/`) |
| **Task Scope** | `detection`, `segmentation`, `classification`, `pose`, `obb` | `detection` and `segmentation` |
| **Auto-Annotation Pipeline** | Unified modes: **A. Qwen + YOLO + SAM** (`ollama_yolo_sam`) and **B. YOLO + SAM** (`yolo_sam`), plus `ReferenceAnnotationEngine` | **3-Layer `AnnotationIntelligenceEngine`**: (1) raw YOLO proposals (`raw_yolo_predictions`), (2) quality-gated SAM mask refinement (`sam_proposals`) with automatic YOLO fallback, (3) geometry validation & confidence tiering (`High`, `Medium`, `Low`, `No-Detection`) |
| **Dataset Ingestion** | Folders, ZIPs, YOLO datasets, and **`.mp4` video frame extraction** (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.mp4`), `reference` vs `target` roles | Non-destructive folders, ZIPs, and YOLO datasets (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`), `reference` vs `target` roles, EXIF-safe probing, SHA-256 + 64-bit dHash, and duplicate/leakage inspection |
| **Active Learning** | 6 single-strategy modes (`confidence`, `entropy`, `disagreement`, `mask quality`, `class imbalance`, `diversity`) inside `LearningPipeline` | Dedicated `ActiveLearningEngine` with 9 modes including `weighted_composite` (configurable 7-signal `SamplingWeights`), `least_confidence`, `margin`, `entropy`, `mask_quality`, `disagreement`, `class_imbalance`, `diversity`, and `random` |
| **Training & Comparison** | `TrainingEngine` + `LearningPipeline` multi-round stages (`ROUND_STAGES` / `FINAL_STAGES`) with PID-aware attempt recovery | Leakage-free `SeedDatasetPreparer` (SHA-256, dHash, stem & lineage group splits) + Round 1 `YoloTrainer` + Round 2 `ActiveLearningRetrainer` + `RoundComparator` preserving the winner on an identical frozen `validation_digest` |
| **Desktop UI Layout** | 7 primary sidebar tabs (`Home`, `Projects`, `Upload Dataset`, `Auto Annotate`, `Review & Edit`, `Training`, `Export Dataset`) + `Advanced Settings` sub-hub (9 sub-pages) | Linear 11-page pipeline workspace (`1. Dashboard` through `11. Settings`) |
| **Review Studio** | `AnnotationStudioPage` (box/polygon tools, vertex editing, status badges, undo/redo, auto-save) + `ReferenceStudioPage` | `ReviewStudioPage` (`ReviewCanvasView`) with zoom/pan, mask overlay, vertex editing, polygon/box drawing (SAM-refined), single-click **SAM Point Assist**, `[AL]` queue ordering, empty-negative confirmation, and `annotation_history` |
| **Export & Validation** | YOLO Detection, YOLO Segmentation, COCO JSON (det/seg), Pascal VOC XML | Strict YOLO Detection & YOLO Segmentation (`exports/final_dataset/`) verified by `DatasetValidator` for bounds, class IDs, polygon validity, orphan/missing labels, duplicates, and split leakage |
| **Packaging & Launchers** | Windows PyInstaller executable & Inno Setup (`scripts/build_windows.ps1`, `scripts/installer.iss`) + `scripts/start-local-qwen.ps1` | Direct Python launch (`V2/main.py`) with isolated `--data-dir` / `--smoke-test` and standalone `V2/tests/` suite |

**Choosing between V1 and V2:**
- Use **V1** if you want local **Qwen2.5-VL** vision-language assistance (`scripts/start-local-qwen.ps1`), **ONNX / Custom PyTorch** adapters, **MP4 video frame extraction**, **COCO / Pascal VOC** exports, or the Windows `.exe` installer.
- Use **V2** if you want a lean, strictly **YOLO + SAM** workflow with 3-layer SAM quality gating & YOLO fallback, weighted multi-signal Active Learning, SAM Point Assist in Review Studio, leakage-free seed/retraining rounds, and isolated V2 storage.


## Local Qwen on Windows

Keep the Ollama executable at `ollama/app/ollama.exe` and the existing Qwen model store under `ollama-models/`. From the project directory, with the Python environment installed, launch the desktop app with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start-local-qwen.ps1
```

The launcher checks for `qwen2.5vl:3b` on the local Ollama endpoint and starts the bundled Ollama server when needed. You can also use **B. YOLO + SAM** after launching `main.py` directly.

## Screenshots

### Home Workspace & Two-Dataset Upload
![Home Dashboard](docs/images/01_home_dashboard.png)
![Upload Dataset — Reference & Target](docs/images/02_upload_dataset.png)

### Unified Auto Annotate, Review & Edit & Advanced Settings
![Auto Annotate Workspace](docs/images/03_auto_annotate.png)
![Review & Edit Studio](docs/images/04_review_edit.png)
![Advanced Settings Hub](docs/images/05_advanced_settings.png)

## Key Features

- **Streamlined v2.0 Workspace**: 7 primary sections (`Home`, `Projects`, `Upload Dataset`, `Auto Annotate`, `Review & Edit`, `Training`, `Export Dataset`) plus a dedicated `Advanced Settings` sub-hub (`Model Registry`, `Pipeline Builder`, `GPT & Vision Providers`, `Reference Management`, `Inference Configuration`, `Dataset Management`, `Training Configuration`, `Job Recovery`, `Application Settings`).
- **Two Independent Dataset Roles**: Separates `Annotated Dataset — Reference Images` (ground-truth guides reused across jobs without modification) from `Unannotated Dataset — Target Images` (folders, individual files, ZIPs, MP4 video frames, and quality inspection).
- **Project-Scoped & Universal**: Independent task, class taxonomy, confidence thresholds, post-processing, refinement, review, and export configs per project (zero hardcoded classes or paths).
- **Auto-annotation modes** — **A. Qwen + YOLO + SAM** uses local Qwen vision with YOLO proposals and SAM masks. **B. YOLO + SAM** uses the local detection and segmentation weights directly.
- **Secure API Configuration & Cost Controls**: Windows Credential Manager (`keyring`) & key-file secret loading, API key sanitization across logs/errors, pre-batch confirmation notices, SQLite API token ledger (`api_usage_logs`), and mid-batch cancellation/resume without duplicate calls.
- **Interactive Review & Edit Studio**: `QGraphicsView` canvas with bounding box & polygon tools, vertex editing, mask overlays, clear Reference GT / AI Prediction / Human-Corrected / Verified status badges, undo/redo, review queues, auto-save, and audit history.
- **Resilient Batch Automation & Export**: Checkpointed batch pipeline with class-specific thresholds, NMS, duplicate removal, Pause/Resume/Cancel/Crash Recovery, YOLO training/validation/active learning, and multi-format export (YOLO Detection, YOLO Segmentation, COCO JSON, Pascal VOC XML).

## Installation & Launch (Development)

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\activate
uv pip install -r requirements.txt

python main.py
```

Custom external storage directory:
```powershell
python main.py --data-dir D:\AutoAnnotationsData
```

## Running Tests

```powershell
$env:QT_QPA_PLATFORM="offscreen"
pytest
```

## Packaging Windows Executable & Installer

```powershell
.\scripts\build_windows.ps1
```

This builds `dist\Auto-Annotations\Auto-Annotations.exe` and `dist\Auto-Annotations-v1.0.0-win64-portable.zip` (plus `Auto-Annotations-Setup-v1.0.0.exe` if Inno Setup 6 is installed, or install cleanly with `.\scripts\install_windows.ps1`).

## Documentation

- [V2 Platform Guide (YOLO + SAM + Active Learning)](V2/README.md)
- [Architecture Guide](docs/ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Development Progress](DEVELOPMENT_PROGRESS.md)
- [Final Release Report](docs/FINAL_RELEASE_REPORT.md)
