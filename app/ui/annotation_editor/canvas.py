"""Interactive QGraphicsView annotation canvas with zoom, pan, bbox/polygon drawing, and mask overlay."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

from app.database.models import AnnotationRecord
from app.ui.annotation_editor.items import AnnotationGraphicsItem


class CanvasMode(StrEnum):
    SELECT = "select"
    DRAW_BBOX = "draw_bbox"
    DRAW_POLYGON = "draw_polygon"
    SAM_POINT = "sam_point"


class AnnotationCanvasView(QGraphicsView):
    """High-responsiveness QGraphicsView canvas for inspecting and editing annotations."""

    selection_changed = Signal(str)  # annotation_id or ""
    bbox_drawn = Signal(list)        # [x1, y1, x2, y2]
    polygon_drawn = Signal(list)     # [[[x, y], ...]]
    sam_point_clicked = Signal(float, float)
    cursor_moved = Signal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)

        self._mode: CanvasMode = CanvasMode.SELECT
        self._image_item: QGraphicsPixmapItem | None = None
        self._image_bounds = QRectF()
        self._items_by_id: dict[str, AnnotationGraphicsItem] = {}
        self._mask_items: list[QGraphicsPixmapItem] = []

        self._panning = False
        self._pan_start = QPointF()
        self._space_held = False

        # Active drawing primitives
        self._bbox_start: QPointF | None = None
        self._draft_rect_item: QGraphicsRectItem | None = None
        self._poly_points: list[list[float]] = []
        self._draft_poly_item: QGraphicsPathItem | None = None

        self.show_labels = True
        self.show_confidence = True
        self.mask_opacity = 0.28

        self._scene.selectionChanged.connect(self._on_scene_selection_changed)

    def set_mode(self, mode: CanvasMode) -> None:
        self._clear_draft_shapes()
        self._mode = mode
        if mode == CanvasMode.SELECT:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, image_path: Path | None) -> bool:
        """Load image onto the scene cleanly without retaining previous scene pixmaps."""
        self._clear_draft_shapes()
        self._items_by_id.clear()
        self._mask_items.clear()
        self._scene.clear()
        self._image_item = None
        self._image_bounds = QRectF()

        if image_path is None or not image_path.exists():
            return False

        pm = QPixmap(str(image_path))
        if pm.isNull():
            return False

        self._image_item = self._scene.addPixmap(pm)
        self._image_item.setZValue(0)
        self._image_bounds = QRectF(0.0, 0.0, float(pm.width()), float(pm.height()))
        self._scene.setSceneRect(self._image_bounds.adjusted(-20, -20, 20, 20))
        self.fit_image()
        return True

    def set_annotations(
        self,
        annotations: list[AnnotationRecord],
        color_by_class: dict[str, str],
        on_geometry_committed: Callable[[AnnotationRecord, list[float] | None, list[list[list[float]]] | None, str], None],
        selected_id: str | None = None,
    ) -> None:
        """Render all annotation items and optional saved mask PNG overlays."""
        for item in self._items_by_id.values():
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        for m_item in self._mask_items:
            if m_item.scene() is self._scene:
                self._scene.removeItem(m_item)
        self._items_by_id.clear()
        self._mask_items.clear()

        if self._image_bounds.isEmpty():
            return

        for ann in annotations:
            if ann.mask_path:
                m_path = Path(ann.mask_path)
                if m_path.exists():
                    m_pm = QPixmap(str(m_path))
                    if not m_pm.isNull():
                        m_item = self._scene.addPixmap(m_pm)
                        m_item.setZValue(5)
                        m_item.setOpacity(self.mask_opacity)
                        self._mask_items.append(m_item)

            color = color_by_class.get(ann.class_name, "#38BDF8")
            item = AnnotationGraphicsItem(
                record=ann,
                class_color=color,
                image_bounds=self._image_bounds,
                show_labels=self.show_labels,
                show_confidence=self.show_confidence,
                mask_opacity=self.mask_opacity,
                on_geometry_committed=on_geometry_committed,
            )
            self._scene.addItem(item)
            self._items_by_id[ann.id] = item
            if selected_id and ann.id == selected_id:
                item.setSelected(True)

    def select_annotation(self, annotation_id: str | None) -> None:
        self._scene.blockSignals(True)
        self._scene.clearSelection()
        if annotation_id and annotation_id in self._items_by_id:
            self._items_by_id[annotation_id].setSelected(True)
        self._scene.blockSignals(False)

    def fit_image(self) -> None:
        if self._image_item is not None and not self._image_bounds.isEmpty():
            self.fitInView(self._image_bounds, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom_in(self) -> None:
        self.scale(1.25, 1.25)

    def zoom_out(self) -> None:
        self.scale(0.8, 0.8)

    def set_mask_opacity(self, opacity: float) -> None:
        self.mask_opacity = max(0.0, min(1.0, opacity))
        for m in self._mask_items:
            m.setOpacity(self.mask_opacity)
        for item in self._items_by_id.values():
            item.mask_opacity = self.mask_opacity
            item.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not self._space_held:
            self._space_held = True
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._mode == CanvasMode.DRAW_POLYGON:
            self._finalize_polygon()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._clear_draft_shapes()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_held = False
            self.set_mode(self._mode)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton or (self._space_held and event.button() == Qt.MouseButton.LeftButton):
            self._panning = True
            self._pan_start = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        scene_pt = self.mapToScene(event.position().toPoint())
        clamped = self._clamp_point(scene_pt)

        if self._mode == CanvasMode.DRAW_BBOX and event.button() == Qt.MouseButton.LeftButton and not self._image_bounds.isEmpty():
            self._bbox_start = clamped
            self._draft_rect_item = self._scene.addRect(
                QRectF(clamped, clamped),
                QPen(QColor("#F59E0B"), 2.0, Qt.PenStyle.DashLine),
                QBrush(QColor(245, 158, 11, 35)),
            )
            self._draft_rect_item.setZValue(50)
            event.accept()
            return

        if self._mode == CanvasMode.DRAW_POLYGON and not self._image_bounds.isEmpty():
            if event.button() == Qt.MouseButton.LeftButton:
                # Close polygon if clicking close to the starting point
                if len(self._poly_points) >= 3:
                    p0 = self._poly_points[0]
                    if ((clamped.x() - p0[0]) ** 2 + (clamped.y() - p0[1]) ** 2) ** 0.5 <= 10.0:
                        self._finalize_polygon()
                        event.accept()
                        return
                self._poly_points.append([round(clamped.x(), 2), round(clamped.y(), 2)])
                self._update_draft_polygon(clamped)
                event.accept()
                return
            if event.button() == Qt.MouseButton.RightButton and len(self._poly_points) >= 3:
                self._finalize_polygon()
                event.accept()
                return

        if self._mode == CanvasMode.SAM_POINT and event.button() == Qt.MouseButton.LeftButton and not self._image_bounds.isEmpty():
            self.sam_point_clicked.emit(float(clamped.x()), float(clamped.y()))
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return

        scene_pt = self.mapToScene(event.position().toPoint())
        clamped = self._clamp_point(scene_pt)
        self.cursor_moved.emit(int(round(clamped.x())), int(round(clamped.y())))

        if self._mode == CanvasMode.DRAW_BBOX and self._bbox_start is not None and self._draft_rect_item is not None:
            rect = QRectF(self._bbox_start, clamped).normalized()
            self._draft_rect_item.setRect(rect)
            event.accept()
            return

        if self._mode == CanvasMode.DRAW_POLYGON and self._poly_points:
            self._update_draft_polygon(clamped)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.set_mode(self._mode)
            event.accept()
            return

        if self._mode == CanvasMode.DRAW_BBOX and self._bbox_start is not None and event.button() == Qt.MouseButton.LeftButton:
            end_pt = self._clamp_point(self.mapToScene(event.position().toPoint()))
            rect = QRectF(self._bbox_start, end_pt).normalized()
            self._clear_draft_shapes()
            if rect.width() >= 4.0 and rect.height() >= 4.0:
                self.bbox_drawn.emit(
                    [round(rect.left(), 2), round(rect.top(), 2), round(rect.right(), 2), round(rect.bottom(), 2)]
                )
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._mode == CanvasMode.DRAW_POLYGON and len(self._poly_points) >= 3:
            self._finalize_polygon()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _update_draft_polygon(self, cursor_pt: QPointF) -> None:
        if self._draft_poly_item is not None and self._draft_poly_item.scene() is self._scene:
            self._scene.removeItem(self._draft_poly_item)
        path = QPainterPath()
        pts = [QPointF(x, y) for x, y in self._poly_points] + [cursor_pt]
        path.addPolygon(QPolygonF(pts))
        self._draft_poly_item = self._scene.addPath(
            path,
            QPen(QColor("#F59E0B"), 2.0, Qt.PenStyle.DashLine),
            QBrush(QColor(245, 158, 11, 35)),
        )
        self._draft_poly_item.setZValue(50)

    def _finalize_polygon(self) -> None:
        pts = list(self._poly_points)
        self._clear_draft_shapes()
        if len(pts) >= 3:
            self.polygon_drawn.emit([pts])

    def _clear_draft_shapes(self) -> None:
        self._bbox_start = None
        self._poly_points.clear()
        if self._draft_rect_item is not None and self._draft_rect_item.scene() is self._scene:
            self._scene.removeItem(self._draft_rect_item)
        self._draft_rect_item = None
        if self._draft_poly_item is not None and self._draft_poly_item.scene() is self._scene:
            self._scene.removeItem(self._draft_poly_item)
        self._draft_poly_item = None

    def _clamp_point(self, pt: QPointF) -> QPointF:
        if self._image_bounds.isEmpty():
            return pt
        x = max(self._image_bounds.left(), min(self._image_bounds.right(), pt.x()))
        y = max(self._image_bounds.top(), min(self._image_bounds.bottom(), pt.y()))
        return QPointF(x, y)

    def _on_scene_selection_changed(self) -> None:
        selected = self._scene.selectedItems()
        for item in selected:
            if isinstance(item, AnnotationGraphicsItem):
                self.selection_changed.emit(item.record.id)
                return
        self.selection_changed.emit("")
