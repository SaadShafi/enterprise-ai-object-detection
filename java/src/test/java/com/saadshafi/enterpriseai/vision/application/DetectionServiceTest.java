package com.saadshafi.enterpriseai.vision.application;

import static org.assertj.core.api.Assertions.assertThat;

import com.saadshafi.enterpriseai.vision.domain.model.Prediction;
import com.saadshafi.enterpriseai.vision.domain.model.RiskLevel;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionRequest;
import com.saadshafi.enterpriseai.vision.domain.model.DetectionResult;
import com.saadshafi.enterpriseai.vision.domain.policy.RiskPolicy;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class DetectionServiceTest {

    private final List<DetectionResult> audited = new ArrayList<>();

    private DetectionService serviceReturning(double score) {
        return new DetectionService(
                request -> new Prediction(score, List.of("feature_a"), "test-1"),
                (request, result) -> audited.add(result),
                new RiskPolicy(0.5, 0.8));
    }

    @Test
    void classifiesHighScoresAsHighRiskAndAuditsTheDecision() {
        DetectionResult result = serviceReturning(0.93).analyze(new DetectionRequest("abc-123", Map.of("amount", 950.0)));

        assertThat(result.riskLevel()).isEqualTo(RiskLevel.HIGH);
        assertThat(result.modelVersion()).isEqualTo("test-1");
        assertThat(audited).containsExactly(result);
    }

    @Test
    void classifiesLowScoresAsLowRisk() {
        DetectionResult result = serviceReturning(0.1).analyze(new DetectionRequest("abc-123", Map.of()));

        assertThat(result.riskLevel()).isEqualTo(RiskLevel.LOW);
    }
}
