package com.saadshafi.enterpriseai.vision.domain.vision;

/** Axis-aligned box in pixel coordinates with a score and class label. */
public record BoundingBox(double x0, double y0, double x1, double y1, double score, String label) {

    public BoundingBox {
        if (x1 < x0 || y1 < y0) {
            throw new IllegalArgumentException("box corners must be ordered");
        }
        if (score < 0 || score > 1) {
            throw new IllegalArgumentException("score must be within [0, 1]");
        }
        label = label == null ? "object" : label;
    }

    public double area() {
        return (x1 - x0) * (y1 - y0);
    }
}
