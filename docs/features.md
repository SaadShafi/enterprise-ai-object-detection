# Features and API

## What's implemented

- **Detection geometry** (`detection/geometry.py`): IoU, class-aware non-maximum suppression, and letterbox resize with the inverse transform back to original image coordinates
- **YOLO output decoder** (`detection/yolo.py`): turns raw YOLOv8/YOLO11 ONNX output (`[cx, cy, w, h, class scores...]`) into boxes, with confidence filtering, NMS and un-letterboxing. Runs with ONNX Runtime when a model file is supplied (`ML_ONNX_MODEL`)
- **Classical defect detector** (`detection/classical.py`): a working, training-free baseline for surface inspection. It estimates the background with an integral-image box filter, applies a robust anomaly threshold (median + k x MAD), labels connected components and filters by area. Any trained model must beat it
- **Synthetic inspection dataset** (`detection/synthetic.py`): textured surfaces with scratches and spots, plus ground-truth boxes
- **Evaluation** (`detection/metrics.py`): per-class average precision and mAP@0.5 (all-point interpolation, as in PASCAL VOC 2010+)
- **Java post-processing** (`domain/vision`): the same IoU, NMS and letterbox maths in Java, so DJL / ONNX Runtime inference in the JVM produces identical boxes

## API

| Method | Path | Service | Purpose |
| --- | --- | --- | --- |
| POST | `/v1/detections` | Python | Detect defects in a grayscale image (2-D array, max 512x512) |
| POST | `/v1/evaluate` | Python | mAP@0.5 of predictions against ground truth |
| POST | `/api/v1/detections/nms` | Java | Apply NMS to raw candidate boxes |
