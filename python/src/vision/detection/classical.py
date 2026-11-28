"""Training-free surface defect detector (the baseline every model must beat)."""

from __future__ import annotations

from collections import deque

import numpy as np

from vision.detection.geometry import Box


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter in O(1) per pixel using an integral image."""
    padded = np.pad(image.astype(float), radius + 1, mode="edge")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    k = 2 * radius + 1
    h, w = image.shape
    s = (
        integral[k : k + h, k : k + w]
        - integral[:h, k : k + w]
        - integral[k : k + h, :w]
        + integral[:h, :w]
    )
    return np.asarray(s / (k * k), dtype=float)


def connected_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(mask, dtype=bool)
    components = []
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask), strict=True):
        if seen[y, x]:
            continue
        queue, pixels = deque([(int(y), int(x))]), []
        seen[y, x] = True
        while queue:
            cy, cx = queue.popleft()
            pixels.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        components.append(pixels)
    return components


class ClassicalDefectDetector:
    def __init__(self, radius: int = 10, k: float = 8.0, min_area: int = 6) -> None:
        self.radius, self.k, self.min_area = radius, k, min_area

    def detect(self, image: np.ndarray) -> list[Box]:
        if image.ndim != 2:
            raise ValueError("expected a 2-D grayscale image")
        residual = np.abs(image - box_filter(image, self.radius))
        mad = float(np.median(np.abs(residual - np.median(residual)))) or 1e-6
        anomaly = residual > np.median(residual) + self.k * 1.4826 * mad
        boxes = []
        for pixels in connected_components(anomaly):
            if len(pixels) < self.min_area:
                continue
            ys, xs = zip(*pixels, strict=True)
            strength = float(np.mean([residual[p] for p in pixels]))
            score = float(min(strength / (self.k * 1.4826 * mad * 3), 1.0))
            boxes.append(Box(min(xs), min(ys), max(xs) + 1, max(ys) + 1, score))
        return boxes
