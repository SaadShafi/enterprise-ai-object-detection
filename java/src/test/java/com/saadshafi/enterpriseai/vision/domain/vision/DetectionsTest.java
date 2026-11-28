package com.saadshafi.enterpriseai.vision.domain.vision;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.util.List;
import org.junit.jupiter.api.Test;

class DetectionsTest {

    @Test
    void iouOfPartialOverlap() {
        var a = new BoundingBox(0, 0, 10, 10, 0.9, "spot");
        var b = new BoundingBox(5, 0, 15, 10, 0.8, "spot");
        assertThat(Detections.iou(a, b)).isCloseTo(50.0 / 150.0, within(1e-9));
    }

    @Test
    void nmsKeepsBestPerClass() {
        var kept = Detections.nms(List.of(
                new BoundingBox(0, 0, 10, 10, 0.9, "spot"),
                new BoundingBox(1, 1, 10, 10, 0.7, "spot"),
                new BoundingBox(0, 0, 10, 10, 0.6, "scratch")), 0.5);
        assertThat(kept).extracting(BoundingBox::score).containsExactly(0.9, 0.6);
    }

    @Test
    void letterboxRoundTrip() {
        var lb = Detections.Letterbox.fit(1280, 720, 640);
        var back = lb.toOriginal(new BoundingBox(0, 140, 640, 500, 1, "x"));
        assertThat(back.x1()).isCloseTo(1280, within(1e-9));
        assertThat(back.y1()).isCloseTo(720, within(1e-9));
    }

    @Test
    void validation() {
        assertThatThrownBy(() -> new BoundingBox(5, 0, 1, 1, 0.5, "x")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Detections.nms(List.of(), 1.5)).isInstanceOf(IllegalArgumentException.class);
    }
}
