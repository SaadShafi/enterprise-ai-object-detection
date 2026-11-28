"""Synthetic inspection images with scratches and spots, plus ground-truth boxes."""

from __future__ import annotations

import numpy as np

from vision.detection.geometry import Box


def surface_with_defects(
    size: int = 128, n_defects: int = 3, seed: int = 0
) -> tuple[np.ndarray, list[Box]]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    image = 120 + 10 * np.sin(xx / 9.0) + 6 * np.cos(yy / 13.0) + rng.normal(0, 2.0, (size, size))
    truth = []
    for _ in range(n_defects):
        if rng.random() < 0.5:  # spot
            r = int(rng.integers(3, 6))
            cy, cx = (int(v) for v in rng.integers(r + 4, size - r - 4, 2))
            image[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] -= 60
            truth.append(Box(cx - r, cy - r, cx + r + 1, cy + r + 1))
        else:  # horizontal scratch
            length = int(rng.integers(15, 30))
            y = int(rng.integers(5, size - 5))
            x = int(rng.integers(5, size - length - 5))
            image[y : y + 2, x : x + length] += 70
            truth.append(Box(x, y, x + length, y + 2))
    return image, truth
