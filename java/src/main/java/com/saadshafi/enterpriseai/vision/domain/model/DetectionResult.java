package com.saadshafi.enterpriseai.vision.domain.model;

import java.util.List;

/** Outcome returned to callers and written to the audit trail. */
public record DetectionResult(
        String subjectId,
        double score,
        RiskLevel riskLevel,
        List<String> reasons,
        String modelVersion) {

    public DetectionResult {
        reasons = reasons == null ? List.of() : List.copyOf(reasons);
    }
}
