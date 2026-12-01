# AUTO-ANNOTATIONS — Universal AI-Powered Annotation Platform

A production-grade, modular Windows desktop application built with Python 3.12, PySide6, SQLite, OpenCV, PyTorch, Ultralytics, ONNX Runtime, and SAM2/MobileSAM for semi-automatic computer vision annotation, human review, dataset validation, multi-format export, and training preparation.

## Key Features

- **Project-Scoped & Universal**: Independent task, class taxonomy, confidence thresholds, post-processing, refinement, review, and export configs per project (zero hardcoded classes or paths).
- **Multi-Framework Model Adapters**: Ultralytics YOLO Detection, YOLO Segmentation, Custom PyTorch/TorchScript, ONNX Runtime (Detection/Segmentation/Classification/OBB), SAM2 (`sam2.1_hiera_tiny`/`small`), MobileSAM, and OpenAI **GPT Vision** (`gpt-6-luna` default via official OpenAI Responses API) + **GPT + SAM2** candidate-box-to-mask refinement, with single-active-model memory management for 8 GB RAM laptops.
- **Secure API Configuration & Cost Controls**: Windows Credential Manager (`keyring`) secret storage, API key sanitization across logs/errors, pre-batch confirmation notices, honest pricing status, SQLite API token ledger (`api_usage_logs`), and mid-batch cancellation/resume without duplicate calls.
- **Interactive Human Review Studio**: `QGraphicsView` canvas with bounding box & polygon tools, vertex editing, mask overlays, clear AI vs. Human status styles, undo/redo, review queues, auto-save, and audit history.
- **Resilient Batch Automation**: Two-pass low-RAM batch pipeline with class-specific thresholds, NMS, duplicate removal, SQLite item-level checkpointing for Pause/Resume/Cancel/Crash Recovery, and JSON processing reports.
- **Non-Destructive Data & Export Engine**: Imports images, `.mp4` videos, ZIP archives, and YOLO datasets without modifying originals; runs quality inspection; splits train/val/test sets; exports YOLO Detection, YOLO Segmentation, COCO JSON, and Pascal VOC XML; prepares augmented YOLO training sets and tracks experiments.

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

- [Architecture Guide](docs/ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Development Progress](DEVELOPMENT_PROGRESS.md)
- [Final Release Report](docs/FINAL_RELEASE_REPORT.md)
