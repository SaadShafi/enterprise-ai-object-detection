"""Boxes, IoU, non-maximum suppression and letterbox transforms."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0
    label: str = "defect"

    @property
    def area(self) -> float:
        return max(self.x1 - self.x0, 0.0) * max(self.y1 - self.y0, 0.0)


def iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list[Box], iou_threshold: float = 0.5) -> list[Box]:
    """Class-aware greedy NMS: keep the highest-scoring box, drop overlapping ones."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be within [0, 1]")
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        if all(k.label != box.label or iou(k, box) <= iou_threshold for k in kept):
            kept.append(box)
    return kept


@dataclass(frozen=True)
class Letterbox:
    """Resize keeping aspect ratio into a square canvas, padding the rest (as YOLO expects)."""

    scale: float
    pad_x: float
    pad_y: float

    @classmethod
    def fit(cls, width: int, height: int, target: int = 640) -> Letterbox:
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        scale = min(target / width, target / height)
        return cls(scale, (target - width * scale) / 2, (target - height * scale) / 2)

    def to_original(self, box: Box) -> Box:
        return Box(
            (box.x0 - self.pad_x) / self.scale,
            (box.y0 - self.pad_y) / self.scale,
            (box.x1 - self.pad_x) / self.scale,
            (box.y1 - self.pad_y) / self.scale,
            box.score,
            box.label,
        )
