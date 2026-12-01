"""AI Model Registry, Configuration, Memory Control, and Live Test Inference UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import NormalizedAnnotation, TaskType
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, VALID_DETAIL_LEVELS
from app.modules.model_adapters.base import AdapterType
from app.modules.model_adapters.factory import ModelAdapterFactory, inspect_weights_file
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import FunctionWorker


class RegisterModelDialog(QDialog):
    """Dialog to register external AI weights and inspect capabilities."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Register AI Model")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        w_row = QHBoxLayout()
        self.weights_edit = QLineEdit()
        self.weights_edit.setPlaceholderText("Select .pt, .pth, or .onnx weights file (or api://openai/<model> for GPT Vision)...")
        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.clicked.connect(self._browse_weights)
        w_row.addWidget(self.weights_edit, stretch=1)
        w_row.addWidget(self.browse_btn)

        self.name_edit = QLineEdit()
        self.adapter_combo = QComboBox()
        self.adapter_combo.addItems(ModelAdapterFactory.supported_types())
        self.adapter_combo.currentTextChanged.connect(self._on_adapter_changed)
        self.task_combo = QComboBox()
        self.task_combo.addItems([t.value for t in TaskType])
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 4096)
        self.imgsz_spin.setValue(640)
        self.notes_edit = QLineEdit()

        self.probe_info_lbl = QLabel("Browse a model file to auto-detect architecture and class names.")
        self.probe_info_lbl.setWordWrap(True)
        self.probe_info_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")

        form.addRow("Weights File / URI *", w_row)
        form.addRow("Model Name *", self.name_edit)
        form.addRow("Adapter Type *", self.adapter_combo)
        form.addRow("Primary Task *", self.task_combo)
        form.addRow("Input Size", self.imgsz_spin)
        form.addRow("Notes", self.notes_edit)
        form.addRow("Detected Metadata", self.probe_info_lbl)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout.addLayout(form)
        layout.addWidget(buttons)
        self._probed_classes: dict[str, str] = {}

    def _on_adapter_changed(self, adapter_type: str) -> None:
        is_gpt = adapter_type == AdapterType.GPT_VISION.value
        self.browse_btn.setEnabled(not is_gpt)
        self.imgsz_spin.setEnabled(not is_gpt)
        if is_gpt:
            if not self.weights_edit.text().strip() or not self.weights_edit.text().startswith("api://"):
                self.weights_edit.setText(f"api://openai/{DEFAULT_GPT_MODEL_ID}")
            if not self.name_edit.text().strip():
                self.name_edit.setText("GPT Vision (OpenAI)")
            idx = self.task_combo.findText(TaskType.DETECTION.value)
            if idx >= 0:
                self.task_combo.setCurrentIndex(idx)
            self.probe_info_lbl.setText(
                f"API vision provider using OpenAI Responses API (default model={DEFAULT_GPT_MODEL_ID})."
            )

    def _browse_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Model Weights",
            "",
            "Model Files (*.pt *.pth *.onnx);;All Files (*.*)",
        )
        if not path:
            return
        p = Path(path)
        self.weights_edit.setText(str(p))
        if not self.name_edit.text().strip():
            self.name_edit.setText(p.stem)
        try:
            info = inspect_weights_file(p)
            a_idx = self.adapter_combo.findText(str(info.get("adapter_type", "")))
            if a_idx >= 0:
                self.adapter_combo.setCurrentIndex(a_idx)
            t_idx = self.task_combo.findText(str(info.get("task_type", "")))
            if t_idx >= 0:
                self.task_combo.setCurrentIndex(t_idx)
            sz = info.get("input_size", [640, 640])
            if isinstance(sz, list) and sz:
                self.imgsz_spin.setValue(int(sz[0]))
            self._probed_classes = dict(info.get("class_names", {}))
            cls_preview = ", ".join(list(self._probed_classes.values())[:8])
            if len(self._probed_classes) > 8:
                cls_preview += f" (+{len(self._probed_classes) - 8} more)"
            self.probe_info_lbl.setText(
                f"Detected adapter={info.get('adapter_type')}, task={info.get('task_type')}, "
                f"classes={len(self._probed_classes)} [{cls_preview}]"
            )
        except Exception as exc:
            self.probe_info_lbl.setText(f"Inspection warning: {exc}")

    def payload(self) -> dict[str, Any]:
        adapter = self.adapter_combo.currentText()
        if adapter == AdapterType.GPT_VISION.value:
            raw_uri = self.weights_edit.text().strip() or f"api://openai/{DEFAULT_GPT_MODEL_ID}"
            model_id = raw_uri.rsplit("/", 1)[-1] if "/" in raw_uri else DEFAULT_GPT_MODEL_ID
            return {
                "name": self.name_edit.text().strip() or f"GPT Vision ({model_id})",
                "weights_path": raw_uri,
                "adapter_type": adapter,
                "task_type": self.task_combo.currentText(),
                "config": {"model_id": model_id, "detail_level": "auto"},
                "notes": self.notes_edit.text().strip(),
                "probe_capabilities": False,
            }
        sz = int(self.imgsz_spin.value())
        cfg: dict[str, Any] = {"imgsz": sz, "input_size": [sz, sz]}
        if self._probed_classes:
            cfg["class_names"] = self._probed_classes
        return {
            "name": self.name_edit.text().strip(),
            "weights_path": Path(self.weights_edit.text().strip()),
            "adapter_type": adapter,
            "task_type": self.task_combo.currentText(),
            "config": cfg,
            "notes": self.notes_edit.text().strip(),
        }


class ModelsPage(QWidget):
    """Manage model registry, adapter configurations, active memory unloading, and test inference."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._selected_model_id: str | None = None
        self._build_ui()
        self.ctx.signals.models_updated.connect(self.refresh)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "AI Model Registry & Inference Sandbox",
            "Register YOLO, SAM2, Custom PyTorch, ONNX, and GPT Vision providers without hardcoding weights.",
        )
        scan_btn = QPushButton("Scan Models and GPT")
        scan_btn.clicked.connect(self._scan_default_models)
        reg_btn = QPushButton("+ Register Model")
        reg_btn.setObjectName("PrimaryButton")
        reg_btn.clicked.connect(self._register_model)

        unload_btn = QPushButton("Unload Active Model (Free RAM)")
        unload_btn.setObjectName("DangerButton")
        unload_btn.clicked.connect(self._unload_active)

        header.actions_layout.addWidget(scan_btn)
        header.actions_layout.addWidget(reg_btn)
        header.actions_layout.addWidget(unload_btn)
        root.addWidget(header)

        # Active model memory banner
        mem_bar = QFrame()
        mem_bar.setObjectName("Card")
        mem_row = QHBoxLayout(mem_bar)
        mem_row.setContentsMargins(12, 8, 12, 8)
        self.active_model_lbl = QLabel("Active Loaded Model: None (0 extra model RAM)")
        self.active_model_lbl.setStyleSheet(f"color: {COLORS['cyan']}; font-weight: 600; background: transparent;")
        mem_row.addWidget(self.active_model_lbl, stretch=1)
        root.addWidget(mem_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Registered Models Table
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)

        self.models_table = QTableWidget(0, 5)
        self.models_table.setHorizontalHeaderLabels(["Model Name", "Adapter", "Task", "Status", "Weights File"])
        self.models_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.models_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.models_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.models_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.models_table.verticalHeader().setVisible(False)
        self.models_table.currentCellChanged.connect(self._on_model_selected)

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load Into Memory")
        self.load_btn.setObjectName("SuccessButton")
        self.load_btn.clicked.connect(self._load_selected_model)
        self.del_btn = QPushButton("Remove Registration")
        self.del_btn.setObjectName("DangerButton")
        self.del_btn.clicked.connect(self._delete_selected_model)
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.del_btn)
        btn_row.addStretch(1)

        left_layout.addWidget(self.models_table, stretch=1)
        left_layout.addLayout(btn_row)

        # Right: Config & Live Single-Image Test Inference
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(10)

        cfg_lbl = QLabel("Adapter Configuration & Class Mapping (JSON)")
        cfg_lbl.setObjectName("SectionTitle")
        self.cfg_editor = QPlainTextEdit()
        self.cfg_editor.setMaximumHeight(150)
        self.cfg_editor.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')
        save_cfg_btn = QPushButton("Save Model Config")
        save_cfg_btn.clicked.connect(self._save_model_config)

        test_hdr = QHBoxLayout()
        test_lbl = QLabel("Live Model Inference Test")
        test_lbl.setObjectName("SectionTitle")
        self.test_conf_spin = QDoubleSpinBox()
        self.test_conf_spin.setRange(0.01, 0.99)
        self.test_conf_spin.setValue(0.25)
        self.test_conf_spin.setSingleStep(0.05)
        self.test_btn = QPushButton("Test on Image...")
        self.test_btn.setObjectName("PrimaryButton")
        self.test_btn.clicked.connect(self._run_test_inference)
        test_hdr.addWidget(test_lbl)
        test_hdr.addStretch(1)
        test_hdr.addWidget(QLabel("Conf:"))
        test_hdr.addWidget(self.test_conf_spin)
        test_hdr.addWidget(self.test_btn)

        self.test_preview_lbl = QLabel("Run 'Test on Image...' to verify real predictions.")
        self.test_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.test_preview_lbl.setMinimumHeight(210)
        self.test_preview_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_canvas']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
        )

        self.test_output_txt = QPlainTextEdit()
        self.test_output_txt.setReadOnly(True)
        self.test_output_txt.setMaximumHeight(130)

        right_layout.addWidget(cfg_lbl)
        right_layout.addWidget(self.cfg_editor)
        right_layout.addWidget(save_cfg_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        # GPT Vision Provider Quick Settings Panel (active when GPT Vision row is selected)
        self.gpt_panel = QFrame()
        self.gpt_panel.setObjectName("Card")
        gpt_form = QFormLayout(self.gpt_panel)
        gpt_form.setContentsMargins(10, 10, 10, 10)
        gpt_form.setSpacing(6)
        gpt_hdr = QLabel("GPT Vision API Provider Settings")
        gpt_hdr.setObjectName("SectionTitle")
        self.gpt_model_edit = QLineEdit(DEFAULT_GPT_MODEL_ID)
        self.gpt_detail_combo = QComboBox()
        self.gpt_detail_combo.addItems(list(VALID_DETAIL_LEVELS))
        self.gpt_max_batch_spin = QSpinBox()
        self.gpt_max_batch_spin.setRange(1, 100)
        self.gpt_max_batch_spin.setValue(10)
        self.gpt_timeout_spin = QSpinBox()
        self.gpt_timeout_spin.setRange(5, 600)
        self.gpt_timeout_spin.setSuffix(" s")
        self.gpt_timeout_spin.setValue(60)
        self.gpt_retry_spin = QSpinBox()
        self.gpt_retry_spin.setRange(0, 6)
        self.gpt_retry_spin.setValue(2)
        self.gpt_prompt_edit = QLineEdit()
        self.gpt_prompt_edit.setPlaceholderText("Optional domain prompt guidance for GPT Vision...")
        save_gpt_btn = QPushButton("Save GPT Provider Config")
        save_gpt_btn.setObjectName("SuccessButton")
        save_gpt_btn.clicked.connect(self._save_gpt_provider_config)

        gpt_form.addRow(gpt_hdr)
        gpt_form.addRow("GPT Model ID", self.gpt_model_edit)
        gpt_form.addRow("Image Detail Level", self.gpt_detail_combo)
        gpt_form.addRow("Max Images / Batch", self.gpt_max_batch_spin)
        gpt_form.addRow("Request Timeout", self.gpt_timeout_spin)
        gpt_form.addRow("Retry Count", self.gpt_retry_spin)
        gpt_form.addRow("Prompt Instructions", self.gpt_prompt_edit)
        gpt_form.addRow("", save_gpt_btn)
        self.gpt_panel.setVisible(False)
        right_layout.addWidget(self.gpt_panel)

        right_layout.addLayout(test_hdr)
        right_layout.addWidget(self.test_preview_lbl, stretch=1)
        right_layout.addWidget(self.test_output_txt)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([540, 480])
        root.addWidget(splitter, stretch=1)

    def _scan_default_models(self) -> None:
        self.ctx.discover_default_models()
        self.ctx.signals.models_updated.emit()

    def refresh(self) -> None:
        models = self.ctx.model_registry.list_models()
        self.models_table.setRowCount(len(models))
        for r, m in enumerate(models):
            name_item = QTableWidgetItem(m.name)
            name_item.setData(Qt.ItemDataRole.UserRole, m.id)
            self.models_table.setItem(r, 0, name_item)
            self.models_table.setItem(r, 1, QTableWidgetItem(m.adapter_type))
            self.models_table.setItem(r, 2, QTableWidgetItem(m.task_type))
            if m.adapter_type == AdapterType.GPT_VISION.value:
                st_txt = "API Key Ready" if self.ctx.gpt_settings_manager.has_api_key() else "API Key Required"
            elif m.adapter_type == AdapterType.GEMINI_VISION.value:
                st_txt = "API Key Ready" if self.ctx.gemini_settings_manager.has_api_key() else "API Key Required"
            else:
                st_txt = "Available" if m.is_available else "Missing File"
            self.models_table.setItem(r, 3, QTableWidgetItem(st_txt))
            self.models_table.setItem(r, 4, QTableWidgetItem(m.weights_path))
        self._update_active_banner()

    def _update_active_banner(self) -> None:
        info = self.ctx.inference_engine.active_model_info()
        rss = self.ctx.hardware_manager.current_process_ram_mb()
        if info:
            self.active_model_lbl.setText(
                f"Active Loaded Model: {info['name']} ({info['adapter_type']}, device={info['device']}) | Process RAM: {rss:.1f} MB"
            )
        else:
            self.active_model_lbl.setText(f"Active Loaded Model: None | Process RAM: {rss:.1f} MB")

    def _on_model_selected(self, row: int, _c: int, _pr: int, _pc: int) -> None:
        if row < 0:
            self._selected_model_id = None
            self.gpt_panel.setVisible(False)
            return
        item = self.models_table.item(row, 0)
        if not item:
            return
        self._selected_model_id = str(item.data(Qt.ItemDataRole.UserRole))
        rec = self.ctx.model_registry.get_model(self._selected_model_id)
        self.cfg_editor.setPlainText(json.dumps(rec.config, indent=2))
        is_gpt = rec.adapter_type == AdapterType.GPT_VISION.value
        self.gpt_panel.setVisible(is_gpt)
        if is_gpt:
            g = self.ctx.gpt_settings_manager.load()
            self.gpt_model_edit.setText(str(rec.config.get("model_id", g.model_id)))
            d_idx = self.gpt_detail_combo.findText(str(rec.config.get("detail_level", g.detail_level)))
            if d_idx >= 0:
                self.gpt_detail_combo.setCurrentIndex(d_idx)
            self.gpt_max_batch_spin.setValue(int(rec.config.get("max_images_per_batch", g.max_images_per_batch)))
            self.gpt_timeout_spin.setValue(int(float(rec.config.get("request_timeout_sec", g.request_timeout_sec))))
            self.gpt_retry_spin.setValue(int(rec.config.get("retry_count", g.retry_count)))
            self.gpt_prompt_edit.setText(str(rec.config.get("custom_instructions", g.custom_instructions)))

    def _save_gpt_provider_config(self) -> None:
        if not self._selected_model_id:
            return
        rec = self.ctx.model_registry.get_model(self._selected_model_id)
        g = self.ctx.gpt_settings_manager.load()
        g.model_id = self.gpt_model_edit.text().strip() or DEFAULT_GPT_MODEL_ID
        g.detail_level = self.gpt_detail_combo.currentText()
        g.max_images_per_batch = int(self.gpt_max_batch_spin.value())
        g.request_timeout_sec = float(self.gpt_timeout_spin.value())
        g.retry_count = int(self.gpt_retry_spin.value())
        g.custom_instructions = self.gpt_prompt_edit.text().strip()
        saved_g = self.ctx.gpt_settings_manager.save(g)

        rec.config.update(
            {
                "model_id": saved_g.model_id,
                "detail_level": saved_g.detail_level,
                "max_images_per_batch": saved_g.max_images_per_batch,
                "request_timeout_sec": saved_g.request_timeout_sec,
                "retry_count": saved_g.retry_count,
                "custom_instructions": saved_g.custom_instructions,
            }
        )
        rec.weights_path = f"api://openai/{saved_g.model_id}"
        self.ctx.model_registry.update_model(rec)
        self.cfg_editor.setPlainText(json.dumps(rec.config, indent=2))
        self.ctx.signals.models_updated.emit()
        self.ctx.signals.settings_updated.emit()
        QMessageBox.information(self, "GPT Provider Saved", f"Updated GPT Vision configuration ({saved_g.model_id}).")

    def _register_model(self) -> None:
        dlg = RegisterModelDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        data = dlg.payload()
        try:
            rec = self.ctx.model_registry.register_model(**data)
            self._selected_model_id = rec.id
            self.ctx.signals.models_updated.emit()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Registration Failed", str(exc))

    def _save_model_config(self) -> None:
        if not self._selected_model_id:
            return
        try:
            parsed = json.loads(self.cfg_editor.toPlainText() or "{}")
            if not isinstance(parsed, dict):
                raise ValueError("Configuration must be a JSON object.")
            rec = self.ctx.model_registry.get_model(self._selected_model_id)
            rec.config = parsed
            self.ctx.model_registry.update_model(rec)
            self.ctx.signals.models_updated.emit()
            QMessageBox.information(self, "Saved", "Model adapter configuration updated.")
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Config", str(exc))

    def _load_selected_model(self) -> None:
        if not self._selected_model_id:
            return
        mid = self._selected_model_id
        self.load_btn.setEnabled(False)
        worker = FunctionWorker(self.ctx.inference_engine.load_model, mid)
        worker.signals.result.connect(lambda _res: self._on_loaded())
        worker.signals.error.connect(lambda err: QMessageBox.critical(self, "Load Error", err.splitlines()[0]))
        worker.signals.finished.connect(lambda: self.load_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_loaded(self) -> None:
        self.refresh()
        if self._selected_model_id:
            rec = self.ctx.model_registry.get_model(self._selected_model_id)
            self.cfg_editor.setPlainText(json.dumps(rec.config, indent=2))

    def _unload_active(self) -> None:
        self.ctx.inference_engine.unload_all()
        self._update_active_banner()

    def _delete_selected_model(self) -> None:
        if not self._selected_model_id:
            return
        if self.ctx.inference_engine.active_model_info() and self.ctx.inference_engine.active_model_info()["model_id"] == self._selected_model_id:
            self.ctx.inference_engine.unload_all()
        self.ctx.model_registry.delete_model(self._selected_model_id)
        self._selected_model_id = None
        self.ctx.signals.models_updated.emit()

    def _run_test_inference(self) -> None:
        if not self._selected_model_id:
            QMessageBox.information(self, "Select Model", "Select a registered model first.")
            return
        img_path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Test Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp)",
        )
        if not img_path_str:
            return
        img_path = Path(img_path_str)
        conf = float(self.test_conf_spin.value())
        mid = self._selected_model_id

        class_names: list[str] | None = None
        if self.ctx.active_project_id:
            class_names = [c.name for c in self.ctx.class_manager.list_classes(self.ctx.active_project_id)]

        self.test_btn.setEnabled(False)
        self.test_output_txt.setPlainText("Running inference in background worker...")

        def _task() -> tuple[np.ndarray, list[NormalizedAnnotation]]:
            bgr = load_image_bgr(img_path)
            if bgr is None:
                raise ValueError(f"Failed to read image: {img_path}")
            preds = self.ctx.inference_engine.predict_image_array(
                model_id=mid,
                image_bgr=bgr,
                image_id="preview",
                conf=conf,
                class_names=class_names,
            )
            return bgr, preds

        worker = FunctionWorker(_task)
        worker.signals.result.connect(self._on_test_inference_result)
        worker.signals.error.connect(lambda err: self.test_output_txt.setPlainText(f"Inference error:\n{err}"))
        worker.signals.finished.connect(lambda: (self.test_btn.setEnabled(True), self._update_active_banner()))
        self.ctx.thread_pool.start(worker)

    def _on_test_inference_result(self, payload: tuple[np.ndarray, list[NormalizedAnnotation]]) -> None:
        bgr, preds = payload
        vis = bgr.copy()
        lines = [f"Predictions returned: {len(preds)}"]
        for p in preds:
            lines.append(
                f"  - [{p.class_id}] {p.class_name} conf={p.confidence:.3f} "
                f"bbox={p.bbox} poly_pts={len(p.polygon[0]) if p.polygon else 0}"
            )
            if p.bbox and len(p.bbox) == 4:
                x1, y1, x2, y2 = [int(round(v)) for v in p.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
                cv2.putText(
                    vis,
                    f"{p.class_name} {p.confidence:.2f}",
                    (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (245, 158, 11),
                    2,
                )
            if p.polygon:
                for ring in p.polygon:
                    pts = np.array(ring, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(vis, [pts], True, (16, 185, 129), 2)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pm = QPixmap.fromImage(qimg).scaled(
            QSize(460, 260),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.test_preview_lbl.setPixmap(pm)
        self.test_output_txt.setPlainText("\n".join(lines))
