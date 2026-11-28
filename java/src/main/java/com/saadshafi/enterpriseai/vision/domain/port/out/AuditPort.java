package com.saadshafi.enterpriseai.vision.domain.port.out;

import com.saadshafi.enterpriseai.vision.domain.model.DetectionRequest;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionResult;

/** Outbound port for the audit trail (log, database or event store). */
@FunctionalInterface
public interface AuditPort {

    void record(DetectionRequest request, DetectionResult result);
}
