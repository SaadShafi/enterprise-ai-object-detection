import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from vision.adapters.api.app import create_app
from vision.config import Settings
from vision.detection.classical import ClassicalDefectDetector, box_filter
from vision.detection.geometry import Box, Letterbox, iou, nms
from vision.detection.metrics import average_precision, mean_average_precision
from vision.detection.synthetic import surface_with_defects
from vision.detection.yolo import decode

TOKEN = "o" * 40


def test_iou_and_nms() -> None:
    a, b = Box(0, 0, 10, 10, 0.9), Box(5, 0, 15, 10, 0.8)
    assert iou(a, b) == pytest.approx(50 / 150)
    assert iou(a, Box(20, 20, 30, 30)) == 0.0
    kept = nms([a, Box(1, 1, 10, 10, 0.7), b, Box(0, 0, 10, 10, 0.6, "scratch")], 0.5)
    assert [k.score for k in kept] == [0.9, 0.8, 0.6]
    with pytest.raises(ValueError):
        nms([], 2.0)


def test_letterbox_round_trip() -> None:
    lb = Letterbox.fit(1280, 720, 640)
    assert lb.scale == 0.5 and lb.pad_y == 140
    back = lb.to_original(Box(0, 140, 640, 500))
    assert (back.x0, back.y0, back.x1, back.y1) == (0, 0, 1280, 720)
    with pytest.raises(ValueError):
        Letterbox.fit(0, 10)


def test_yolo_decoder() -> None:
    lb = Letterbox.fit(640, 640, 640)
    out = np.zeros((6, 3))
    out[:, 0] = [100, 100, 20, 20, 0.9, 0.1]
    out[:, 1] = [102, 101, 20, 20, 0.8, 0.1]  # duplicate, suppressed by NMS
    out[:, 2] = [300, 300, 40, 40, 0.1, 0.05]  # below threshold
    boxes = decode(out, ["scratch", "spot"], lb)
    assert len(boxes) == 1 and boxes[0].label == "scratch"
    with pytest.raises(ValueError):
        decode(np.zeros((5, 2)), ["a", "b"], lb)


def test_box_filter_is_mean() -> None:
    img = np.arange(25, dtype=float).reshape(5, 5)
    assert box_filter(img, 1)[2, 2] == pytest.approx(img[1:4, 1:4].mean())


def test_classical_detector_finds_synthetic_defects() -> None:
    detector = ClassicalDefectDetector()
    preds, truths = [], []
    for seed in range(6):
        image, truth = surface_with_defects(seed=seed)
        preds.append(detector.detect(image))
        truths.append(truth)
    assert mean_average_precision(preds, truths, iou_threshold=0.3) > 0.6
    with pytest.raises(ValueError):
        detector.detect(np.zeros((2, 2, 2)))


def test_ap_edge_cases() -> None:
    assert average_precision([[]], [[]], "defect") == 0.0
    assert mean_average_precision([[]], [[]]) == 0.0
    assert average_precision([[Box(0, 0, 1, 1)]], [[Box(0, 0, 1, 1)]], "defect") == 1.0
    with pytest.raises(ValueError):
        average_precision([[]], [], "defect")


def test_api() -> None:
    client = TestClient(create_app(Settings(environment="test", service_token=SecretStr(TOKEN))))
    h = {"X-Service-Token": TOKEN}
    image, _ = surface_with_defects(size=64, seed=1)
    found = client.post("/v1/detections", json={"image": image.round(1).tolist()}, headers=h)
    assert found.status_code == 200 and len(found.json()) >= 1
    ragged = client.post("/v1/detections", json={"image": [[1.0] * 8] * 7 + [[1.0] * 9]}, headers=h)
    assert ragged.status_code == 422
    box = {"x0": 0, "y0": 0, "x1": 5, "y1": 5}
    m = client.post(
        "/v1/evaluate", json={"predictions": [[box]], "ground_truth": [[box]]}, headers=h
    )
    assert m.json()["map"] == 1.0
    bad = client.post("/v1/evaluate", json={"predictions": [], "ground_truth": [[box]]}, headers=h)
    assert bad.status_code == 422
