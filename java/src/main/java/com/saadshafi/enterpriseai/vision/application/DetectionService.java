package com.saadshafi.enterpriseai.vision.application;

import com.saadshafi.enterpriseai.vision.domain.model.Prediction;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionRequest;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionResult;
import com.saadshafi.enterpriseai.vision.domain.policy.RiskPolicy;
import com.saadshafi.enterpriseai.vision.domain.port.in.AnalyzeDetectionUseCase;
import com.saadshafi.enterpriseai.vision.domain.port.out.AuditPort;
import com.saadshafi.enterpriseai.vision.domain.port.out.ModelInferencePort;
import java.util.Objects;

/**
 * Application service (use case). Framework-free: it only knows ports, which keeps it
 * testable without Spring and lets adapters be swapped (Adapter + Strategy patterns).
 */
public final class DetectionService implements AnalyzeDetectionUseCase {

    private final ModelInferencePort inference;
    private final AuditPort audit;
    private final RiskPolicy policy;

    public DetectionService(ModelInferencePort inference, AuditPort audit, RiskPolicy policy) {
        this.inference = Objects.requireNonNull(inference);
        this.audit = Objects.requireNonNull(audit);
        this.policy = Objects.requireNonNull(policy);
    }

    @Override
    public DetectionResult analyze(DetectionRequest request) {
        Prediction prediction = inference.predict(request);
        DetectionResult result = new DetectionResult(
                request.subjectId(),
                prediction.score(),
                policy.classify(prediction.score()),
                prediction.reasons(),
                prediction.modelVersion());
        audit.record(request, result);
        return result;
    }
}
