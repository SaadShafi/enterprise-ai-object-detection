package com.saadshafi.enterpriseai.vision.domain.vision;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** IoU, class-aware NMS and letterbox maths, identical to the Python implementation. */
public final class Detections {

    private Detections() {
    }

    public static double iou(BoundingBox a, BoundingBox b) {
        double ix = Math.max(0, Math.min(a.x1(), b.x1()) - Math.max(a.x0(), b.x0()));
        double iy = Math.max(0, Math.min(a.y1(), b.y1()) - Math.max(a.y0(), b.y0()));
        double inter = ix * iy;
        double union = a.area() + b.area() - inter;
        return union > 0 ? inter / union : 0;
    }

    public static List<BoundingBox> nms(List<BoundingBox> boxes, double iouThreshold) {
        if (iouThreshold < 0 || iouThreshold > 1) {
            throw new IllegalArgumentException("iouThreshold must be within [0, 1]");
        }
        List<BoundingBox> sorted = new ArrayList<>(boxes);
        sorted.sort(Comparator.comparingDouble(BoundingBox::score).reversed());
        List<BoundingBox> kept = new ArrayList<>();
        for (BoundingBox candidate : sorted) {
            boolean overlaps = kept.stream().anyMatch(
                    k -> k.label().equals(candidate.label()) && iou(k, candidate) > iouThreshold);
            if (!overlaps) {
                kept.add(candidate);
            }
        }
        return List.copyOf(kept);
    }

    /** Letterbox parameters for resizing an image into a square model input. */
    public record Letterbox(double scale, double padX, double padY) {

        public static Letterbox fit(int width, int height, int target) {
            if (width <= 0 || height <= 0 || target <= 0) {
                throw new IllegalArgumentException("dimensions must be positive");
            }
            double scale = Math.min((double) target / width, (double) target / height);
            return new Letterbox(scale, (target - width * scale) / 2, (target - height * scale) / 2);
        }

        public BoundingBox toOriginal(BoundingBox b) {
            return new BoundingBox((b.x0() - padX) / scale, (b.y0() - padY) / scale, (b.x1() - padX) / scale,
                    (b.y1() - padY) / scale, b.score(), b.label());
        }
    }
}
