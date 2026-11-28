"""Average precision and mAP@IoU (all-point interpolation)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vision.detection.geometry import Box, iou


def average_precision(
    preds: Sequence[Sequence[Box]],
    truths: Sequence[Sequence[Box]],
    label: str,
    iou_threshold: float = 0.5,
) -> float:
    """``preds[i]`` and ``truths[i]`` are the boxes for image ``i``."""
    if len(preds) != len(truths):
        raise ValueError("predictions and ground truth must cover the same images")
    scored = [(b.score, i, b) for i, ps in enumerate(preds) for b in ps if b.label == label]
    scored.sort(key=lambda t: t[0], reverse=True)
    gts = [[t for t in ts if t.label == label] for ts in truths]
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return 0.0
    matched = [np.zeros(len(g), dtype=bool) for g in gts]
    tp = np.zeros(len(scored))
    for k, (_, img, box) in enumerate(scored):
        overlaps = [iou(box, g) for g in gts[img]]
        if overlaps:
            j = int(np.argmax(overlaps))
            if overlaps[j] >= iou_threshold and not matched[img][j]:
                matched[img][j] = True
                tp[k] = 1
    cum_tp = np.cumsum(tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(scored) + 1)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def mean_average_precision(
    preds: Sequence[Sequence[Box]], truths: Sequence[Sequence[Box]], iou_threshold: float = 0.5
) -> float:
    labels = {b.label for ts in truths for b in ts}
    if not labels:
        return 0.0
    return float(np.mean([average_precision(preds, truths, lab, iou_threshold) for lab in labels]))
