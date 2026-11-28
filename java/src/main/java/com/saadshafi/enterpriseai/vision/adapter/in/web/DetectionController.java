package com.saadshafi.enterpriseai.vision.adapter.in.web;

import com.saadshafi.enterpriseai.vision.domain.vision.BoundingBox;
import com.saadshafi.enterpriseai.vision.domain.vision.Detections;
import jakarta.validation.Valid;
import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import java.util.List;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/detections")
public class DetectionController {

    @PostMapping("/nms")
    public List<BoundingBox> nms(@Valid @RequestBody NmsRequest body) {
        return Detections.nms(body.boxes(), body.iouThreshold());
    }

    public record NmsRequest(@NotNull @Size(max = 10_000) List<BoundingBox> boxes,
            @DecimalMin("0.0") @DecimalMax("1.0") double iouThreshold) {
    }
}
