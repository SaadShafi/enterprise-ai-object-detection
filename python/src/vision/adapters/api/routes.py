"""Detection endpoints."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from vision.detection.classical import ClassicalDefectDetector
from vision.detection.geometry import Box
from vision.detection.metrics import mean_average_precision


class BoxModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x0: float
    y0: float
    x1: float
    y1: float
    score: float = Field(default=1.0, ge=0, le=1)
    label: str = Field(default="defect", max_length=50)


class DetectIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: list[list[float]] = Field(min_length=8, max_length=512)


class EvaluateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: list[list[BoxModel]] = Field(max_length=1_000)
    ground_truth: list[list[BoxModel]] = Field(max_length=1_000)
    iou_threshold: float = Field(default=0.5, gt=0, le=1)


def build_router() -> APIRouter:
    router = APIRouter(prefix="/v1")
    detector = ClassicalDefectDetector()

    @router.post("/detections", response_model=list[BoxModel])
    def detect(body: DetectIn) -> list[BoxModel]:
        widths = {len(row) for row in body.image}
        if len(widths) != 1 or not 8 <= widths.pop() <= 512:
            raise HTTPException(status_code=422, detail="image must be rectangular, 8-512 px wide")
        boxes = detector.detect(np.array(body.image, dtype=float))
        return [
            BoxModel(x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1, score=b.score, label=b.label)
            for b in boxes
        ]

    @router.post("/evaluate")
    def evaluate(body: EvaluateIn) -> dict[str, float]:
        if len(body.predictions) != len(body.ground_truth):
            raise HTTPException(status_code=422, detail="one prediction list per image required")
        preds = [[Box(**b.model_dump()) for b in img] for img in body.predictions]
        truths = [[Box(**b.model_dump()) for b in img] for img in body.ground_truth]
        return {"map": round(mean_average_precision(preds, truths, body.iou_threshold), 4)}

    return router
