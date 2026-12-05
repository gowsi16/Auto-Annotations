"""Desktop controls for dataset preparation and iterative learning."""

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from app.core.config import get_install_dir
from app.modules.training_engine.active_learning import STRATEGIES
from app.modules.training_engine.pipeline import FINAL_STAGES, ROUND_STAGES
from app.workers.base_worker import CancellationToken, FunctionWorker


class LearningPipelinePage(QWidget):
    def __init__(self, context, open_review):
        super().__init__()
        self.ctx = context
        self.service = context.learning_pipeline
        self.open_review = open_review
        self.token = None
        self.worker = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Dataset Preparation and Active Learning"))
        form = QFormLayout()
        layout.addLayout(form)
        self.reference = QComboBox()
        self.target = QComboBox()
        self.task = QComboBox()
        self.task.addItems(["detection", "segmentation"])
        self.weights = QLineEdit(str(get_install_dir() / "models" / "yolo11n.pt"))
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        model_row = QHBoxLayout()
        model_row.addWidget(self.weights)
        model_row.addWidget(browse)
        self.sam = QComboBox()
        self.mode = QComboBox()
        self.mode.addItem("YOLO + SAM", "yolo_sam")
        self.mode.addItem("Qwen + YOLO + SAM", "gpt_yolo_sam")
        self.strategy = QComboBox()
        self.strategy.addItems(STRATEGIES)
        self.export_format = QComboBox()
        self.export_format.addItems(["yolo_detection", "yolo_segmentation", "coco_detection", "coco_segmentation"])
        self.options = QPlainTextEdit(json.dumps({
            "seed": 42, "validation_fraction": 0.2, "letterbox_size": 0,
            "confidence": 0.25, "iou": 0.45, "batch": 1, "review_limit": 25,
            "training": {"epochs": 10, "imgsz": 640, "batch": 2, "device": "cpu",
                         "workers": 0, "learning_rate": 0.01, "optimizer": "auto",
                         "patience": 50, "save_period": -1, "copy_paste": 0.0},
        }, indent=2))
        self.options.setMaximumHeight(130)
        for label, widget in (("Reference dataset", self.reference), ("Target dataset", self.target),
                              ("Task", self.task), ("Initial YOLO weights or architecture", model_row),
                              ("SAM model", self.sam), ("Annotation mode", self.mode),
                              ("Sampling strategy", self.strategy), ("Export format", self.export_format),
                              ("Pipeline options (JSON)", self.options)):
            form.addRow(label, widget)
        self.create_button = QPushButton("Create Pipeline")
        self.create_button.clicked.connect(self._create)
        layout.addWidget(self.create_button)

        controls = QFormLayout()
        layout.addLayout(controls)
        self.pipelines = QComboBox()
        self.pipelines.currentIndexChanged.connect(self._history)
        self.round = QSpinBox()
        self.round.setRange(1, 999)
        self.round.valueChanged.connect(self._history)
        self.stage = QComboBox()
        for stage in ("inspect", *ROUND_STAGES, *FINAL_STAGES):
            self.stage.addItem(stage.replace("_", " ").title(), stage)
        for label, widget in (("Pipeline", self.pipelines), ("Round", self.round), ("Stage", self.stage)):
            controls.addRow(label, widget)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.run_button = QPushButton("Run Stage")
        self.run_button.clicked.connect(self._run)
        self.resume_button = QPushButton("Run to Review")
        self.resume_button.clicked.connect(self._resume)
        self.review_button = QPushButton("Open Ranked Review Queue")
        self.review_button.clicked.connect(self._review)
        self.cancel_button = QPushButton("Cancel Stage")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(lambda: self.token.cancel() if self.token else None)
        for button in (self.run_button, self.resume_button, self.review_button, self.cancel_button):
            buttons.addWidget(button)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMinimumHeight(155)
        layout.addWidget(self.history)

    def refresh(self):
        pid = self.ctx.active_project_id
        for combo in (self.reference, self.target, self.sam):
            combo.clear()
        if pid:
            for dataset in self.ctx.dataset_manager.list_datasets(pid):
                (self.reference if dataset.role == "reference" else self.target).addItem(dataset.name, dataset.id)
        for model in self.ctx.combined_predictor.list_available_sam_models():
            self.sam.addItem(model.name, model.id)
        self._load_pipelines()

    def _load_pipelines(self, preferred=None):
        selected = preferred or self.pipelines.currentData()
        self.pipelines.blockSignals(True)
        self.pipelines.clear()
        for pipeline in self.service.list(self.ctx.active_project_id):
            config = json.loads(pipeline["config_json"])
            self.pipelines.addItem(f'{pipeline["created_at"][:16]} · {config["task"]} · {pipeline["id"][:8]}',
                                   pipeline["id"])
        index = self.pipelines.findData(selected)
        if index >= 0:
            self.pipelines.setCurrentIndex(index)
        self.pipelines.blockSignals(False)
        self._history()

    def _browse(self):
        selected, _ = QFileDialog.getOpenFileName(self, "Choose YOLO configuration or checkpoint",
                                                  self.weights.text(), "YOLO files (*.pt *.yaml *.yml)")
        if selected:
            self.weights.setText(selected)

    def _create(self):
        try:
            options = json.loads(self.options.toPlainText())
            weights = Path(self.weights.text()).resolve()
            if not weights.is_file() or not self.sam.currentData():
                raise ValueError("Select existing YOLO weights or configuration and a SAM model.")
            options.update(reference_id=self.reference.currentData(), target_id=self.target.currentData(),
                           task=self.task.currentText(), weights=str(weights), sam_model_id=self.sam.currentData(),
                           mode=self.mode.currentData(), strategy=self.strategy.currentText(),
                           export_format=self.export_format.currentText())
            self._load_pipelines(self.service.create(self.ctx.active_project_id, options))
        except (ValueError, TypeError, AttributeError) as exc:
            QMessageBox.warning(self, "Pipeline Configuration", str(exc))
        except Exception as exc:
            QMessageBox.warning(self, "Pipeline Creation Failed", str(exc))

    def _history(self):
        identifier = self.pipelines.currentData()
        rows = self.service.history(identifier) if identifier else []
        self.history.setPlainText("\n".join(
            f'Round {row["round_number"]} · {row["stage"]} · {row["status"]} · {row["progress"]}'
            + (f'\n{directory}' if (directory := json.loads(row["result_json"]).get("directory")) else "")
            for row in rows
        ))

    def _run(self):
        self._start(self.service.run, self.stage.currentData())

    def _resume(self):
        self._start(self.service.resume_round)

    def _start(self, operation, *args):
        identifier = self.pipelines.currentData()
        if not identifier or self.token:
            return
        self.token = CancellationToken()
        self.worker = FunctionWorker(operation, identifier, self.round.value(), *args,
                                     token=self.token, pass_progress=True)
        self.worker.signals.progress.connect(self._progress)
        self.worker.signals.error.connect(self._error)
        self.worker.signals.finished.connect(self._finished)
        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setRange(0, 0)
        self.ctx.thread_pool.start(self.worker)

    def _progress(self, current, total, message):
        self.progress.setRange(0, total)
        self.progress.setValue(current)
        self.progress.setFormat(f"{message} (%p%)")

    def _error(self, error):
        QMessageBox.warning(self, "Pipeline Stage Failed", error.splitlines()[0])

    def _finished(self):
        self.token = None
        self.worker = None
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.progress.setFormat("Stage finished")
        self.run_button.setEnabled(True)
        self.resume_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._history()
        self.ctx.signals.models_updated.emit()
        self.ctx.signals.annotations_updated.emit(self.ctx.active_project_id or "")

    def _review(self):
        try:
            selection = self.service.result(self.pipelines.currentData(), self.round.value(), "select")
            self.open_review(selection["target_id"], selection["image_ids"])
        except Exception as exc:
            QMessageBox.warning(self, "Review Queue", str(exc))
