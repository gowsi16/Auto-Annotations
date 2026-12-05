# AUTO-ANNOTATIONS V2 — YOLO + SAM + Active Learning

Completely independent local computer-vision auto-annotation platform built strictly with **YOLO** and **SAM** (zero Qwen, Gemini, OpenAI, Ollama, or cloud LLM dependencies). V1 remains completely untouched.

## Architecture & Directory Structure

```
V2/
├── main.py                  # Independent V2 entry point (--data-dir, --smoke-test)
├── app.py                   # V2ApplicationContext wiring all engines
├── config/                  # Isolated V2 config & directory settings
├── core/                    # Types, geometry/mask quality, EXIF-safe IO, SQLite DB, workers
├── dataset/                 # Import (ZIP/folder/YOLO), inspection, grouping, reports
├── engines/
│   ├── registry.py          # Local-only YOLO & SAM checkpoint registry
│   ├── yolo/                # YOLO detection & segmentation engine
│   └── sam/                 # SAM2 / MobileSAM prompt refinement with quality fallback
├── annotation/              # 3-layer Annotation Intelligence & resumable Final Annotator
├── training/                # Leakage-free Seed Preparer, Round 1 Trainer, Round 2 Retrainer
├── active_learning/         # Multi-signal uncertainty, mask quality, imbalance & diversity
├── review/                  # Human Review state transitions & audit history
├── evaluation/              # Frozen-val Round Comparator & YOLO Export Validator
├── export/                  # Approved ground-truth YOLO exporter (exports/final_dataset/)
├── ui/                      # 11-page responsive PySide6 Dark Industrial desktop UI
├── models/                  # V2 local checkpoints (also reads sibling ../models read-only)
├── projects/                # V2 training runs, round datasets & job checkpoints
├── reports/                 # Inspection, active learning, comparison & validation reports
├── exports/                 # final_dataset/ output layout
└── tests/                   # Independent V2 unit, integration & UI tests
```

## Launch V2

From the project root:

```powershell
.\.venv\Scripts\python.exe V2\main.py
```

Custom isolated data workspace:

```powershell
.\.venv\Scripts\python.exe V2\main.py --data-dir D:\AutoAnnotationsV2Data
```

## Run V2 Test Suite

```powershell
$env:QT_QPA_PLATFORM="offscreen"
.\.venv\Scripts\python.exe -m pytest V2\tests -c V2\pytest.ini
```
