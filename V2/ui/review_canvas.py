"""Interactive QGraphicsView Review Canvas: zoom, pan, mask overlay, polygon vertex edit, draw."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from core.types import AnnotationRecord


class CanvasTool(StrEnum):
    SELECT = "select"
    DRAW_POLYGON = "draw_polygon"
    DRAW_BBOX = "draw_bbox"
    SAM_POINT = "sam_point"


class _VertexHandle(QGraphicsEllipseItem):
    """Draggable polygon vertex handle inside ReviewCanvas."""

    def __init__(self, ring_idx: int, pt_idx: int, x: float, y: float, on_move: Callable[[int, int, float, float], None], on_commit: Callable[[], None]) -> None:
        super().__init__(-4.5, -4.5, 9.0, 9.0)
        self.ring_idx = ring_idx
        self.pt_idx = pt_idx
        self._on_move = on_move
        self._on_commit = on_commit
        self.setPos(x, y)
        self.setBrush(QBrush(QColor("#F59E0B")))
        self.setPen(QPen(QColor("#0B0F14"), 1.5))
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(30)

    def itemChange(self, change, value):  # type: ignore[override]
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and isinstance(value, QPointF):
            self._on_move(self.ring_idx, self.pt_idx, float(value.x()), float(value.y()))
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        super().mouseReleaseEvent(event)
        self._on_commit()


class ReviewCanvasView(QGraphicsView):
    """Responsive annotation viewer and polygon/box/SAM-point editor."""

    annotation_selected = Signal(str)
    polygon_edited = Signal(str, list)       # annotation_id, updated_polygon
    polygon_drawn = Signal(list)             # [[[x, y], ...]]
    bbox_drawn = Signal(list)                # [x1, y1, x2, y2]
    sam_point_clicked = Signal(float, float)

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
        self.setMouseTracking(True)

        self._tool = CanvasTool.SELECT
        self._image_bounds = QRectF()
        self._panning = False
        self._pan_start = QPointF()
        self._draft_poly: list[list[float]] = []
        self._draft_path: QGraphicsPathItem | None = None
        self._bbox_start: QPointF | None = None
        self._draft_rect: QGraphicsRectItem | None = None
        self._selected_id: str | None = None
        self._show_masks = True
        self._poly_items: dict[str, QGraphicsPolygonItem] = {}
        self._handles: list[_VertexHandle] = []
        self._annotations_by_id: dict[str, AnnotationRecord] = {}

    def set_tool(self, tool: CanvasTool) -> None:
        self._clear_draft()
        self._tool = tool
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor if tool == CanvasTool.SELECT else Qt.CursorShape.CrossCursor)

    def set_show_masks(self, enabled: bool) -> None:
        self._show_masks = enabled

    def load_image(self, path: Path | None) -> bool:
        self._clear_draft()
        self._handles.clear()
        self._poly_items.clear()
        self._annotations_by_id.clear()
        self._scene.clear()
        self._image_bounds = QRectF()
        if path is None or not path.is_file():
            return False
        pm = QPixmap(str(path))
        if pm.isNull():
            return False
        img_item = self._scene.addPixmap(pm)
        img_item.setZValue(0)
        self._image_bounds = QRectF(0.0, 0.0, float(pm.width()), float(pm.height()))
        self._scene.setSceneRect(self._image_bounds.adjusted(-20, -20, 20, 20))
        self.fitInView(self._image_bounds, Qt.AspectRatioMode.KeepAspectRatio)
        return True

    def render_annotations(
        self,
        annotations: list[AnnotationRecord],
        color_by_class: dict[str, str],
        selected_id: str | None = None,
    ) -> None:
        for item in list(self._scene.items()):
            if item.zValue() > 0:
                self._scene.removeItem(item)
        self._handles.clear()
        self._poly_items.clear()
        self._annotations_by_id = {a.id: a for a in annotations}
        self._selected_id = selected_id

        for ann in annotations:
            color = QColor(color_by_class.get(ann.class_name, "#38BDF8"))
            is_sel = ann.id == selected_id
            if self._show_masks and ann.mask_path and Path(ann.mask_path).is_file():
                m_pm = QPixmap(ann.mask_path)
                if not m_pm.isNull():
                    m_item = QGraphicsPixmapItem(m_pm)
                    m_item.setOpacity(0.45)
                    m_item.setZValue(5)
                    self._scene.addItem(m_item)

            pen = QPen(QColor("#F59E0B") if is_sel else color, 2.5 if is_sel else 1.8)
            fill = QColor(color)
            fill.setAlpha(60 if is_sel else 32)
            if ann.polygon and ann.polygon[0]:
                qpoly = QPolygonF([QPointF(float(pt[0]), float(pt[1])) for pt in ann.polygon[0]])
                p_item = self._scene.addPolygon(qpoly, pen, QBrush(fill))
                p_item.setZValue(10)
                p_item.setData(0, ann.id)
                self._poly_items[ann.id] = p_item
                if is_sel:
                    self._spawn_vertex_handles(ann)
                anchor = qpoly.boundingRect().topLeft()
            elif ann.bbox and len(ann.bbox) == 4:
                x1, y1, x2, y2 = ann.bbox
                r_item = self._scene.addRect(QRectF(x1, y1, x2 - x1, y2 - y1), pen, QBrush(fill))
                r_item.setZValue(10)
                r_item.setData(0, ann.id)
                anchor = QPointF(x1, y1)
            else:
                continue

            lbl = QGraphicsSimpleTextItem(f"{ann.class_name} ({ann.confidence:.2f}) [{ann.review_status}]")
            lbl.setBrush(QBrush(QColor("#FFFFFF")))
            lbl.setPos(anchor.x(), max(0.0, anchor.y() - 16.0))
            lbl.setZValue(20)
            self._scene.addItem(lbl)

    def _spawn_vertex_handles(self, ann: AnnotationRecord) -> None:
        if not ann.polygon:
            return
        pts = [list(pt) for pt in ann.polygon[0]]

        def _on_move(r_idx: int, p_idx: int, nx: float, ny: float) -> None:
            pts[p_idx] = [round(nx, 2), round(ny, 2)]
            if ann.id in self._poly_items:
                self._poly_items[ann.id].setPolygon(QPolygonF([QPointF(p[0], p[1]) for p in pts]))

        def _on_commit() -> None:
            self.polygon_edited.emit(ann.id, [pts])

        for idx, pt in enumerate(pts):
            handle = _VertexHandle(0, idx, float(pt[0]), float(pt[1]), _on_move, _on_commit)
            self._scene.addItem(handle)
            self._handles.append(handle)

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in {Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton} and self._tool == CanvasTool.SELECT:
            self._panning = True
            self._pan_start = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        scene_pt = self.mapToScene(event.position().toPoint())
        if self._tool == CanvasTool.SAM_POINT and event.button() == Qt.MouseButton.LeftButton:
            self.sam_point_clicked.emit(float(scene_pt.x()), float(scene_pt.y()))
            return
        if self._tool == CanvasTool.DRAW_BBOX and event.button() == Qt.MouseButton.LeftButton:
            self._bbox_start = scene_pt
            self._draft_rect = self._scene.addRect(QRectF(scene_pt, scene_pt), QPen(QColor("#F59E0B"), 2.0))
            self._draft_rect.setZValue(25)
            return
        if self._tool == CanvasTool.DRAW_POLYGON:
            if event.button() == Qt.MouseButton.LeftButton:
                self._draft_poly.append([round(float(scene_pt.x()), 2), round(float(scene_pt.y()), 2)])
                self._refresh_draft_poly()
                return
            if event.button() == Qt.MouseButton.RightButton and len(self._draft_poly) >= 3:
                poly = [list(self._draft_poly)]
                self._clear_draft()
                self.polygon_drawn.emit(poly)
                return

        if self._tool == CanvasTool.SELECT and event.button() == Qt.MouseButton.LeftButton:
            clicked = self.itemAt(event.position().toPoint())
            if clicked is not None and isinstance(clicked.data(0), str):
                self.annotation_selected.emit(clicked.data(0))
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            return
        if self._tool == CanvasTool.DRAW_BBOX and self._bbox_start is not None and self._draft_rect is not None:
            cur = self.mapToScene(event.position().toPoint())
            self._draft_rect.setRect(QRectF(self._bbox_start, cur).normalized())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._tool == CanvasTool.DRAW_BBOX and self._bbox_start is not None and self._draft_rect is not None:
            rect = self._draft_rect.rect()
            self._clear_draft()
            if rect.width() >= 4.0 and rect.height() >= 4.0:
                self.bbox_drawn.emit([round(rect.left(), 2), round(rect.top(), 2), round(rect.right(), 2), round(rect.bottom(), 2)])
            return
        super().mouseReleaseEvent(event)

    def _refresh_draft_poly(self) -> None:
        if self._draft_path is not None and self._draft_path.scene() is self._scene:
            self._scene.removeItem(self._draft_path)
        if not self._draft_poly:
            return
        path = QPainterPath(QPointF(self._draft_poly[0][0], self._draft_poly[0][1]))
        for pt in self._draft_poly[1:]:
            path.lineTo(pt[0], pt[1])
        self._draft_path = self._scene.addPath(path, QPen(QColor("#38BDF8"), 2.0))
        self._draft_path.setZValue(25)

    def _clear_draft(self) -> None:
        self._draft_poly.clear()
        self._bbox_start = None
        if self._draft_path is not None and self._draft_path.scene() is self._scene:
            self._scene.removeItem(self._draft_path)
        self._draft_path = None
        if self._draft_rect is not None and self._draft_rect.scene() is self._scene:
            self._scene.removeItem(self._draft_rect)
        self._draft_rect = None
