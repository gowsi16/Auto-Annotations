# AUTO-ANNOTATIONS — Universal AI-Powered Annotation Platform

A modular desktop application built with Python 3.12, PySide6, SQLite, OpenCV, PyTorch, Ultralytics YOLO, SAM2/MobileSAM, local Qwen vision-language models (default `qwen2.5vl:3b`) through Ollama for unified two-dataset AI auto-annotation, human review, multi-format export, and YOLO training preparation.

> **Looking for Auto-Annotations V2?** See [V2/README.md](V2/README.md) for the independent local **YOLO + SAM + Active Learning** platform (zero LLM/cloud dependencies).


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
