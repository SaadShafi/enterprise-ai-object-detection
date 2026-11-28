package com.saadshafi.enterpriseai.vision.domain.port.in;

import com.saadshafi.enterpriseai.vision.domain.model.DetectionRequest;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionResult;

/** Inbound port (driving side): what the outside world can ask this service to do. */
public interface AnalyzeDetectionUseCase {

    DetectionResult analyze(DetectionRequest request);
}
