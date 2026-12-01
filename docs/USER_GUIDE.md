# AUTO-ANNOTATIONS User Guide

## 1. Launching & Storage Configuration

Launch from source:
```powershell
.\.venv\Scripts\python.exe main.py
```
Or launch the packaged Windows executable (`Auto-Annotations.exe`).

To store datasets, masks, exports, backups, and SQLite databases on a specific drive (recommended on Windows machines with limited `C:` space), open **Settings -> Change Storage Folder...** or pass `--data-dir D:\AutoAnnotationsData`.

## 2. Standard & Manual Reference Workflow

1. **Create a Project (`Projects`)**: Choose project name, primary task (`detection` or `segmentation`), and define project-specific classes (zero hardcoded labels). Save or reload JSON project templates anytime.
2. **Import Data (`Datasets` or `Reference Studio`)**: Import folders of `.jpg`/`.jpeg`/`.png`/`.bmp` images, `.zip` archives, existing YOLO datasets, or extract frames from `.mp4` videos without altering original source files. Run **Quality Inspection** to detect duplicates, corrupt files, resolution stats, class distributions, and label issues.
3. **Manual Reference Annotation (`Reference Studio`)**:
   - Configure the project's **Ref Target** count (any number — not hardcoded to 10 or 100) and select reference images manually or with **Auto-Select N Refs**.
   - Add, rename, remove, and assign project classes (including hotkeys `1`–`9`), draw/edit bounding boxes and segmentation polygons, zoom/pan, undo/redo (`Ctrl+Z`/`Ctrl+Y`), and auto-save edits to SQLite.
   - Run **Validate All Reference GT** to check for missing classes, unannotated images, or invalid bounding box / polygon geometries, and click **Verify Ground Truth (`V`)** to promote completed reference images.
   - Track progress live (`Verified GT: X / Target`, selected vs remaining non-reference images) and export reference annotations independently in YOLO Detection, YOLO Segmentation, COCO JSON, or Pascal VOC XML.
   - Choose your next step:
     - **Train / Fine-tune from Reference GT** -> opens **Training** scoped strictly to Verified Ground Truth reference images, then register the trained model directly from Experiment Comparison.
     - **Use Existing Pretrained Model (No Training)** -> opens **Pipelines** to auto-annotate remaining non-reference images without modifying Verified Ground Truth.
     - **Use Existing Custom Model** -> opens **Models** to register `.pt`/`.onnx` custom weights.
4. **Register Models & API Providers (`Models` & `Settings`)**:
   - Local `.pt`, `.pth`, or `.onnx` weights (YOLO Detection, YOLO Segmentation, Custom PyTorch, ONNX, SAM2 `sam2.1_hiera_*`, MobileSAM) in `models/` are discovered automatically or can be registered manually.
   - To enable **GPT Vision** (`gpt-6-luna` default via official OpenAI Responses API), open **Settings -> OpenAI / GPT Vision API Configuration**, save your OpenAI API key (stored in Windows Credential Manager, never in plain config or logs), set your model ID, and run **Test API Connection**.
5. **Configure & Run Batch Auto-Annotation (`Pipelines` & `Jobs`)**:
   - Choose a **Prediction Provider**: `YOLO Detection`, `YOLO Segmentation`, `GPT Vision Detection`, or `GPT + SAM2 Segmentation` (GPT candidate bounding boxes refined into segmentation masks by your chosen local SAM2 model).
   - For GPT Vision, configure image detail level (`auto`/`low`/`high`/`original`), max images per batch, request timeout, retry count, optional prompt instructions, target project classes, and batch image scope. Before starting a GPT batch, confirm the chargeable API prompt dialog. Keep **Skip Verified Reference Ground Truth images** enabled so Verified Ground Truth remains isolated.
6. **Human Review (`Annotation Studio`)**:
   - **Visual Status**: Dashed teal (`GPT?` / `GPT+SAM2?` `pending_review` with model-estimated confidence & uncertainty indicator), Dashed cyan/class-accent (`AI`), Solid green (`OK` Approved), Solid blue (`EDIT` Corrected), Solid violet (`MAN` Manual), Solid gold (`GT` Verified Ground Truth), Dotted rose (`REJ` Rejected).
   - **Tools**: Select/Move/Resize BBox, Draw BBox, Draw Polygon, Edit/Insert/Delete Polygon Vertices, SAM Point/Box refinement, Class assignment, Accept (`A`), Reject (`R`), Delete (`Del`), Undo (`Ctrl+Z`) / Redo (`Ctrl+Y`).
7. **Export & Training Preparation (`Exports` & `Training`)**:
   - Apply deterministic train/val/test splits.
   - Export human-approved/corrected/manual + Verified Ground Truth annotations by default to YOLO Detection, YOLO Segmentation, COCO JSON, or Pascal VOC XML (+ optional ZIP).
   - Prepare augmented YOLO training datasets, run YOLO training/validation, compare experiments, rank uncertain samples via Active Learning, and run iterative pseudo-labeling rounds.
