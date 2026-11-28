"""Decoder for YOLOv8 / YOLO11 ONNX outputs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vision.detection.geometry import Box, Letterbox, nms


def decode(
    output: np.ndarray,
    labels: Sequence[str],
    letterbox: Letterbox,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[Box]:
    """``output`` has shape (4 + n_classes, n_anchors): cx, cy, w, h, then class scores."""
    if output.ndim != 2 or output.shape[0] != 4 + len(labels):
        raise ValueError("unexpected YOLO output shape")
    preds = output.T
    scores = preds[:, 4:]
    class_ids = scores.argmax(axis=1)
    confidences = scores.max(axis=1)
    boxes = []
    for (cx, cy, w, h), cls, conf in zip(preds[:, :4], class_ids, confidences, strict=True):
        if conf < conf_threshold:
            continue
        candidate = Box(
            cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, float(conf), labels[int(cls)]
        )
        boxes.append(letterbox.to_original(candidate))
    return nms(boxes, iou_threshold)


class OnnxYoloDetector:  # pragma: no cover - needs a model file and onnxruntime
    def __init__(self, model_path: Path, labels: Sequence[str], size: int = 640) -> None:
        import onnxruntime as ort

        self._session: Any = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self._labels = list(labels)
        self._size = size

    def detect(self, image_rgb: np.ndarray) -> list[Box]:
        h, w = image_rgb.shape[:2]
        lb = Letterbox.fit(w, h, self._size)
        canvas = np.full((self._size, self._size, 3), 114, dtype=np.float32)
        nh, nw = round(h * lb.scale), round(w * lb.scale)
        ys = (np.arange(nh) / lb.scale).astype(int).clip(0, h - 1)
        xs = (np.arange(nw) / lb.scale).astype(int).clip(0, w - 1)
        top, left = round(lb.pad_y), round(lb.pad_x)
        canvas[top : top + nh, left : left + nw] = image_rgb[ys][:, xs]
        tensor = (canvas / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
        name = self._session.get_inputs()[0].name
        output = self._session.run(None, {name: tensor})[0][0]
        return decode(output, self._labels, lb)
