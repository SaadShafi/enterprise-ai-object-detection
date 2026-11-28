# Object and Defect Detection

**Project 6 of 16 in [Enterprise AI Lab](https://github.com/SaadShafi/enterprise-ai-lab)** - Deep Learning - lead language: **Python**

YOLO models trained in Python and served from Java with DJL and ONNX Runtime.

## What you will build

**Java**

- DJL inference service running the exported ONNX model
- REST and gRPC endpoints with batching

**Python**

- YOLO training (Ultralytics) and augmentation
- Evaluation (mAP) and export to ONNX / TensorRT

## Architecture at a glance

```mermaid
flowchart LR
    client["Client / upstream system"] -->|HTTPS + OAuth2 JWT| api
    subgraph java["Java 21 - Spring Boot (hexagonal)"]
        api["REST adapter<br/>/api/v1/detections"] --> uc["Use case<br/>DetectionService"]
        uc --> policy["RiskPolicy<br/>(domain)"]
        uc --> audit["Audit adapter<br/>(masked)"]
        uc --> mlc["ML client adapter<br/>circuit breaker"]
    end
    subgraph py["Python 3.12 - FastAPI (clean architecture)"]
        ep["/v1/predict<br/>service token"] --> svc["PredictionService"] --> strat["ModelStrategy<br/>baseline, then trained model"]
    end
    mlc -->|REST, X-Service-Token| ep
```

Start with the [tutorial](tutorial/01-setup.md).
