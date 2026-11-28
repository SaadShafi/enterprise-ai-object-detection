package com.saadshafi.enterpriseai.vision.domain.port.out;

import com.saadshafi.enterpriseai.vision.domain.model.Prediction;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionRequest;

/** Outbound port (driven side): any model runtime (Python service, ONNX, DJL) can implement it. */
@FunctionalInterface
public interface ModelInferencePort {

    Prediction predict(DetectionRequest request);
}
