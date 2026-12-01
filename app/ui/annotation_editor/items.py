"""Interactive QGraphicsItem primitives for bounding boxes, polygons, masks, and handles."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsRectItem,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

from app.core.annotation_types import ReviewStatus
from app.database.models import AnnotationRecord


STATUS_TAG: dict[str, str] = {
    ReviewStatus.AI_GENERATED.value: "AI",
    ReviewStatus.PENDING_REVIEW.value: "GPT?",
    ReviewStatus.APPROVED.value: "OK",
    ReviewStatus.CORRECTED.value: "EDIT",
    ReviewStatus.REJECTED.value: "REJ",
    ReviewStatus.MANUAL.value: "MAN",
    ReviewStatus.VERIFIED_GROUND_TRUTH.value: "GT",
}

STATUS_ACCENT: dict[str, str] = {
    ReviewStatus.AI_GENERATED.value: "#38BDF8",          # Cyan dashed
    ReviewStatus.PENDING_REVIEW.value: "#2DD4BF",        # Teal dashed (GPT unreviewed)
    ReviewStatus.APPROVED.value: "#10B981",              # Solid green
    ReviewStatus.CORRECTED.value: "#3B82F6",             # Solid blue
    ReviewStatus.REJECTED.value: "#F43F5E",              # Muted rose
    ReviewStatus.MANUAL.value: "#A855F7",                # Violet
    ReviewStatus.VERIFIED_GROUND_TRUTH.value: "#F59E0B", # Industrial Gold GT
}


class ResizeHandleItem(QGraphicsRectItem):
    """Draggable corner/edge resize handle for a bounding box."""

    SIZE = 8.0

    def __init__(self, role: str, owner: AnnotationGraphicsItem) -> None:
        half = self.SIZE / 2.0
        super().__init__(-half, -half, self.SIZE, self.SIZE, owner)
        self.role = role
        self.owner = owner
        self.setBrush(QBrush(QColor("#F8FAFC")))
        self.setPen(QPen(QColor("#0B0F14"), 1.2))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setZValue(30)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.begin_handle_drag()
        event.accept()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        scene_pos = event.scenePos()
        self.owner.drag_resize_handle(self.role, scene_pos)
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.finish_geometry_drag("Resize bounding box")
        event.accept()


class VertexHandleItem(QGraphicsEllipseItem):
    """Draggable polygon vertex handle (right-click removes vertex if > 3 points)."""

    SIZE = 8.0

    def __init__(self, ring_idx: int, pt_idx: int, owner: AnnotationGraphicsItem) -> None:
        half = self.SIZE / 2.0
        super().__init__(-half, -half, self.SIZE, self.SIZE, owner)
        self.ring_idx = ring_idx
        self.pt_idx = pt_idx
        self.owner = owner
        self.setBrush(QBrush(QColor("#F59E0B")))
        self.setPen(QPen(QColor("#0B0F14"), 1.2))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setZValue(32)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.owner.delete_polygon_vertex(self.ring_idx, self.pt_idx)
            event.accept()
            return
        self.owner.begin_handle_drag()
        event.accept()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.owner.drag_polygon_vertex(self.ring_idx, self.pt_idx, event.scenePos())
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.owner.finish_geometry_drag("Edit polygon vertex")
        event.accept()


class AnnotationGraphicsItem(QGraphicsObject):
    """Interactive graphics representation of a bbox and/or polygon annotation."""

    def __init__(
        self,
        record: AnnotationRecord,
        class_color: str,
        image_bounds: QRectF,
        show_labels: bool = True,
        show_confidence: bool = True,
        mask_opacity: float = 0.25,
        on_geometry_committed: Callable[[AnnotationRecord, list[float] | None, list[list[list[float]]] | None, str], None] | None = None,
    ) -> None:
        super().__init__()
        self.record = record
        self.class_color = class_color
        self.image_bounds = image_bounds
        self.show_labels = show_labels
        self.show_confidence = show_confidence
        self.mask_opacity = mask_opacity
        self.on_geometry_committed = on_geometry_committed

        self._bbox: list[float] | None = deepcopy(record.bbox)
        self._polygon: list[list[list[float]]] | None = deepcopy(record.polygon)
        self._orig_bbox: list[float] | None = deepcopy(record.bbox)
        self._orig_polygon: list[list[list[float]]] | None = deepcopy(record.polygon)
        self._move_start_scene: QPointF | None = None

        self._resize_handles: list[ResizeHandleItem] = []
        self._vertex_handles: list[VertexHandleItem] = []

        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setZValue(10)

    def boundingRect(self) -> QRectF:
        rect = self._compute_geometry_rect()
        # Expand margin slightly for label tag and pen width
        return rect.adjusted(-10.0, -28.0, 120.0, 10.0)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        if self._polygon:
            for ring in self._polygon:
                if len(ring) >= 3:
                    poly = QPolygonF([QPointF(pt[0], pt[1]) for pt in ring])
                    path.addPolygon(poly)
                    path.closeSubpath()
        if path.isEmpty() and self._bbox and len(self._bbox) == 4:
            x1, y1, x2, y2 = self._bbox
            path.addRect(QRectF(x1, y1, max(2.0, x2 - x1), max(2.0, y2 - y1)))
        return path

    def _compute_geometry_rect(self) -> QRectF:
        if self._bbox and len(self._bbox) == 4:
            x1, y1, x2, y2 = self._bbox
            return QRectF(min(x1, x2), min(y1, y2), max(2.0, abs(x2 - x1)), max(2.0, abs(y2 - y1)))
        if self._polygon:
            xs = [pt[0] for ring in self._polygon for pt in ring]
            ys = [pt[1] for ring in self._polygon for pt in ring]
            if xs and ys:
                return QRectF(min(xs), min(ys), max(2.0, max(xs) - min(xs)), max(2.0, max(ys) - min(ys)))
        return QRectF(0, 0, 10, 10)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        status = self.record.review_status
        is_selected = self.isSelected()

        # Visual style strictly distinguishes AI vs Approved vs Corrected vs Rejected vs Manual
        if status == ReviewStatus.AI_GENERATED.value:
            pen_color = QColor(self.class_color)
            pen_style = Qt.PenStyle.DashLine
            fill_alpha = int(self.mask_opacity * 140)
            badge_bg = QColor("#0E7490")
        elif status == ReviewStatus.PENDING_REVIEW.value:
            pen_color = QColor("#2DD4BF")
            pen_style = Qt.PenStyle.DashLine
            fill_alpha = int(self.mask_opacity * 145)
            badge_bg = QColor("#0F766E")
        elif status == ReviewStatus.APPROVED.value:
            pen_color = QColor("#10B981")
            pen_style = Qt.PenStyle.SolidLine
            fill_alpha = int(self.mask_opacity * 150)
            badge_bg = QColor("#065F46")
        elif status == ReviewStatus.CORRECTED.value:
            pen_color = QColor("#3B82F6")
            pen_style = Qt.PenStyle.SolidLine
            fill_alpha = int(self.mask_opacity * 150)
            badge_bg = QColor("#1D4ED8")
        elif status == ReviewStatus.MANUAL.value:
            pen_color = QColor("#A855F7")
            pen_style = Qt.PenStyle.SolidLine
            fill_alpha = int(self.mask_opacity * 150)
            badge_bg = QColor("#6B21A8")
        elif status == ReviewStatus.VERIFIED_GROUND_TRUTH.value:
            pen_color = QColor("#F59E0B")
            pen_style = Qt.PenStyle.SolidLine
            fill_alpha = int(self.mask_opacity * 165)
            badge_bg = QColor("#B45309")
        else:  # REJECTED
            pen_color = QColor("#F43F5E")
            pen_style = Qt.PenStyle.DotLine
            fill_alpha = 20
            badge_bg = QColor("#881337")

        pen = QPen(pen_color, 2.5 if is_selected else 1.8, pen_style)
        pen.setCosmetic(True)
        painter.setPen(pen)

        fill_color = QColor(pen_color)
        fill_color.setAlpha(fill_alpha if not is_selected else min(210, fill_alpha + 40))

        # Draw polygon if present
        if self._polygon:
            painter.setBrush(QBrush(fill_color))
            for ring in self._polygon:
                if len(ring) >= 3:
                    qpoly = QPolygonF([QPointF(pt[0], pt[1]) for pt in ring])
                    painter.drawPolygon(qpoly)

        # Draw bbox outline
        if self._bbox and len(self._bbox) == 4:
            x1, y1, x2, y2 = self._bbox
            rect = QRectF(x1, y1, x2 - x1, y2 - y1)
            if not self._polygon:
                painter.setBrush(QBrush(fill_color))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                b_pen = QPen(pen_color, 1.1, Qt.PenStyle.DashDotLine)
                b_pen.setCosmetic(True)
                painter.setPen(b_pen)
            painter.drawRect(rect)

        if self.show_labels:
            self._paint_label_badge(painter, badge_bg, status)

    def _paint_label_badge(self, painter: QPainter, badge_bg: QColor, status: str) -> None:
        rect = self._compute_geometry_rect()
        tag = STATUS_TAG.get(status, status.upper())
        if status == ReviewStatus.PENDING_REVIEW.value and self.record.provider_type == "gpt_sam2":
            tag = "GPT+SAM2?"
        parts = [f"[{tag}]", self.record.class_name]
        if self.show_confidence and self.record.confidence is not None:
            meta = self.record.metadata or {}
            if meta.get("confidence_kind") == "model_estimated":
                unc = str(meta.get("uncertainty_level", "")).strip()
                parts.append(f"{self.record.confidence:.2f} (est/{unc})" if unc else f"{self.record.confidence:.2f} (est)")
            else:
                parts.append(f"{self.record.confidence:.2f}")
        text = " ".join(parts)

        painter.save()
        font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        if status == ReviewStatus.REJECTED.value:
            font.setStrikeOut(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text) + 10
        th = fm.height() + 4
        lx = rect.left()
        ly = max(0.0, rect.top() - th - 2)
        bg_rect = QRectF(lx, ly, tw, th)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(badge_bg))
        painter.drawRoundedRect(bg_rect, 3, 3)
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(bg_rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._rebuild_handles(bool(value))
            self.setZValue(25 if bool(value) else 10)
        return super().itemChange(change, value)

    def _rebuild_handles(self, selected: bool) -> None:
        for h in self._resize_handles:
            if h.scene():
                h.scene().removeItem(h)
        for v in self._vertex_handles:
            if v.scene():
                v.scene().removeItem(v)
        self._resize_handles.clear()
        self._vertex_handles.clear()

        if not selected:
            return

        if self._bbox and len(self._bbox) == 4 and not self._polygon:
            roles = ("nw", "n", "ne", "w", "e", "sw", "s", "se")
            for role in roles:
                h = ResizeHandleItem(role, self)
                self._resize_handles.append(h)
            self._position_resize_handles()

        if self._polygon:
            for r_idx, ring in enumerate(self._polygon):
                for p_idx, pt in enumerate(ring):
                    vh = VertexHandleItem(r_idx, p_idx, self)
                    vh.setPos(pt[0], pt[1])
                    self._vertex_handles.append(vh)

    def _position_resize_handles(self) -> None:
        if not self._bbox or len(self._bbox) != 4:
            return
        x1, y1, x2, y2 = self._bbox
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        coords = {
            "nw": (x1, y1),
            "n": (mx, y1),
            "ne": (x2, y1),
            "w": (x1, my),
            "e": (x2, my),
            "sw": (x1, y2),
            "s": (mx, y2),
            "se": (x2, y2),
        }
        for h in self._resize_handles:
            cx, cy = coords[h.role]
            h.setPos(cx, cy)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._move_start_scene = event.scenePos()
            self._orig_bbox = deepcopy(self._bbox)
            self._orig_polygon = deepcopy(self._polygon)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if (event.buttons() & Qt.MouseButton.LeftButton) and self._move_start_scene is not None:
            delta = event.scenePos() - self._move_start_scene
            dx, dy = delta.x(), delta.y()
            self.prepareGeometryChange()
            if self._orig_bbox and len(self._orig_bbox) == 4:
                ox1, oy1, ox2, oy2 = self._orig_bbox
                w = ox2 - ox1
                h = oy2 - oy1
                nx1 = max(self.image_bounds.left(), min(self.image_bounds.right() - w, ox1 + dx))
                ny1 = max(self.image_bounds.top(), min(self.image_bounds.bottom() - h, oy1 + dy))
                self._bbox = [round(nx1, 2), round(ny1, 2), round(nx1 + w, 2), round(ny1 + h, 2)]
                eff_dx = nx1 - ox1
                eff_dy = ny1 - oy1
            else:
                eff_dx, eff_dy = dx, dy

            if self._orig_polygon:
                self._polygon = [
                    [
                        [
                            round(max(0.0, min(self.image_bounds.right(), pt[0] + eff_dx)), 2),
                            round(max(0.0, min(self.image_bounds.bottom(), pt[1] + eff_dy)), 2),
                        ]
                        for pt in ring
                    ]
                    for ring in self._orig_polygon
                ]
            self._position_resize_handles()
            for vh in self._vertex_handles:
                if self._polygon:
                    pt = self._polygon[vh.ring_idx][vh.pt_idx]
                    vh.setPos(pt[0], pt[1])
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._move_start_scene is not None:
            self._move_start_scene = None
            if self._bbox != self._orig_bbox or self._polygon != self._orig_polygon:
                if self.on_geometry_committed is not None:
                    self.on_geometry_committed(self.record, deepcopy(self._bbox), deepcopy(self._polygon), "Move annotation")
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Insert a new vertex on the closest polygon edge when double-clicking while selected."""
        if self._polygon and self.isSelected():
            p = event.scenePos()
            px, py = p.x(), p.y()
            best_ring, best_idx, best_dist = 0, 0, float("inf")
            for r_idx, ring in enumerate(self._polygon):
                n = len(ring)
                for i in range(n):
                    ax, ay = ring[i]
                    bx, by = ring[(i + 1) % n]
                    dist = _point_to_segment_distance(px, py, ax, ay, bx, by)
                    if dist < best_dist:
                        best_dist = dist
                        best_ring = r_idx
                        best_idx = i + 1
            if best_dist <= 16.0:
                self._polygon[best_ring].insert(best_idx, [round(px, 2), round(py, 2)])
                self._sync_bbox_from_polygon()
                self._rebuild_handles(True)
                if self.on_geometry_committed is not None:
                    self.on_geometry_committed(self.record, deepcopy(self._bbox), deepcopy(self._polygon), "Add polygon vertex")
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def begin_handle_drag(self) -> None:
        self._orig_bbox = deepcopy(self._bbox)
        self._orig_polygon = deepcopy(self._polygon)

    def drag_resize_handle(self, role: str, scene_pos: QPointF) -> None:
        if not self._bbox or len(self._bbox) != 4:
            return
        x1, y1, x2, y2 = self._bbox
        sx = max(0.0, min(self.image_bounds.right(), scene_pos.x()))
        sy = max(0.0, min(self.image_bounds.bottom(), scene_pos.y()))
        min_sz = 4.0

        if "w" in role:
            x1 = min(sx, x2 - min_sz)
        if "e" in role:
            x2 = max(sx, x1 + min_sz)
        if "n" in role:
            y1 = min(sy, y2 - min_sz)
        if "s" in role:
            y2 = max(sy, y1 + min_sz)

        self.prepareGeometryChange()
        self._bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
        self._position_resize_handles()
        self.update()

    def drag_polygon_vertex(self, ring_idx: int, pt_idx: int, scene_pos: QPointF) -> None:
        if not self._polygon:
            return
        nx = round(max(0.0, min(self.image_bounds.right(), scene_pos.x())), 2)
        ny = round(max(0.0, min(self.image_bounds.bottom(), scene_pos.y())), 2)
        self.prepareGeometryChange()
        self._polygon[ring_idx][pt_idx] = [nx, ny]
        self._sync_bbox_from_polygon()
        for vh in self._vertex_handles:
            if vh.ring_idx == ring_idx and vh.pt_idx == pt_idx:
                vh.setPos(nx, ny)
        self.update()

    def delete_polygon_vertex(self, ring_idx: int, pt_idx: int) -> None:
        if not self._polygon or len(self._polygon[ring_idx]) <= 3:
            return
        self.prepareGeometryChange()
        self._polygon[ring_idx].pop(pt_idx)
        self._sync_bbox_from_polygon()
        self._rebuild_handles(True)
        self.update()
        if self.on_geometry_committed is not None:
            self.on_geometry_committed(self.record, deepcopy(self._bbox), deepcopy(self._polygon), "Remove polygon vertex")

    def finish_geometry_drag(self, description: str) -> None:
        if self._bbox != self._orig_bbox or self._polygon != self._orig_polygon:
            if self.on_geometry_committed is not None:
                self.on_geometry_committed(self.record, deepcopy(self._bbox), deepcopy(self._polygon), description)

    def _sync_bbox_from_polygon(self) -> None:
        if not self._polygon:
            return
        xs = [pt[0] for ring in self._polygon for pt in ring]
        ys = [pt[1] for ring in self._polygon for pt in ring]
        if xs and ys:
            self._bbox = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    proj_x, proj_y = ax + t * dx, ay + t * dy
    return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5
