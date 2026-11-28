# Object and Defect Detection

[![Java CI](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/java-ci.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/java-ci.yml) [![Python CI](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/python-ci.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/python-ci.yml) [![CodeQL](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/codeql.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-object-detection/actions/workflows/codeql.yml) ![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Java](https://img.shields.io/badge/Java-21-orange) ![Python](https://img.shields.io/badge/Python-3.12-blue)

> **Project 6 of 16** in [**Enterprise AI Lab**](https://github.com/SaadShafi/enterprise-ai-lab): open-source, production-grade AI in Java + Python.
> Category: **Deep Learning** - Lead language: **Python**

YOLO models trained in Python and served from Java with DJL and ONNX Runtime.

## What's implemented

- **Detection geometry** (`detection/geometry.py`): IoU, class-aware non-maximum suppression, and letterbox resize with the inverse transform back to original image coordinates
- **YOLO output decoder** (`detection/yolo.py`): turns raw YOLOv8/YOLO11 ONNX output (`[cx, cy, w, h, class scores...]`) into boxes, with confidence filtering, NMS and un-letterboxing. Runs with ONNX Runtime when a model file is supplied (`ML_ONNX_MODEL`)
- **Classical defect detector** (`detection/classical.py`): a working, training-free baseline for surface inspection. It estimates the background with an integral-image box filter, applies a robust anomaly threshold (median + k x MAD), labels connected components and filters by area. Any trained model must beat it
- **Synthetic inspection dataset** (`detection/synthetic.py`): textured surfaces with scratches and spots, plus ground-truth boxes
- **Evaluation** (`detection/metrics.py`): per-class average precision and mAP@0.5 (all-point interpolation, as in PASCAL VOC 2010+)
- **Java post-processing** (`domain/vision`): the same IoU, NMS and letterbox maths in Java, so DJL / ONNX Runtime inference in the JVM produces identical boxes

## API

| Method | Path | Service | Purpose |
| --- | --- | --- | --- |
| POST | `/v1/detections` | Python | Detect defects in a grayscale image (2-D array, max 512x512) |
| POST | `/v1/evaluate` | Python | mAP@0.5 of predictions against ground truth |
| POST | `/api/v1/detections/nms` | Java | Apply NMS to raw candidate boxes |


## Architecture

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

| | Java (enterprise) | Python (AI) |
| --- | --- | --- |
| Role | DJL inference service running the exported ONNX model<br/>REST and gRPC endpoints with batching | YOLO training (Ultralytics) and augmentation<br/>Evaluation (mAP) and export to ONNX / TensorRT |
| Framework | Spring Boot 3, Java 21 | FastAPI, Python 3.12 |
| Architecture | Hexagonal (ports and adapters), enforced by ArchUnit | Clean architecture |

**Target stack:** PyTorch, Ultralytics, ONNX Runtime, DJL, OpenCV, Triton (optional), MLflow

**Design patterns:** Adapter (model runtimes), Strategy (pre/post-processing), Object Pool (inference sessions), Decorator (metrics)

**System design:** Train in Python, serve in Java; dynamic batching, GPU/CPU fallback, edge build for mobile.

**Big data:** Not needed.

## Quick start

```bash
git clone https://github.com/SaadShafi/enterprise-ai-object-detection.git && cd enterprise-ai-object-detection

# Python model service
cd python && uv sync && uv run pytest
ML_ENVIRONMENT=dev uv run uvicorn vision.main:app --reload   # http://localhost:8000/docs

# Java enterprise service (new terminal)
cd java && ./gradlew test bootRun                                  # http://localhost:8080

# Or the whole stack
cp .env.example .env && docker compose up --build
```

## Security

Security is a prerequisite here, not an afterthought:

- OAuth2/OIDC JWT with the `ai.analyze` scope, deny-by-default authorisation
- Validation at every boundary, request size limits, no internal errors leaked
- Service-to-service token (constant-time check); the service refuses to start without secrets outside dev
- Fail-safe circuit breaker: a model outage routes cases to manual review, never auto-approves
- Masked identifiers in the audit trail; non-root, minimal container images
- CodeQL, Dependabot, dependency review and pip-audit on every change

Project focus: Model artifact integrity (checksums, signed artifacts); Upload validation and size limits.
See the [threat model](docs/security/threat-model.md) and [SECURITY.md](SECURITY.md).

## Tutorial

A step-by-step tutorial lives in [`docs/`](docs/index.md) (MkDocs Material):
[setup](docs/tutorial/01-setup.md) - [architecture](docs/tutorial/02-architecture.md) -
[Python service](docs/tutorial/03-python-model-service.md) - [Java service](docs/tutorial/04-java-service.md) -
[security](docs/tutorial/05-security.md) - [deploy and extend](docs/tutorial/06-deploy-and-extend.md)

```bash
pip install mkdocs-material && mkdocs serve   # http://localhost:8000
```

## Repository layout

```text
java/      Spring Boot service (domain, application, adapter, config)
python/    FastAPI model service (domain, application, adapters)
docs/      Tutorial, system design, ADRs, threat model, model card, roadmap
.github/   CI (Java, Python, CodeQL, docs, dependency review), Dependabot, templates
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[Apache License 2.0](LICENSE). Built by [Muhammad Saad Shafi](https://saadshafi.com) as part of [Enterprise AI Lab](https://github.com/SaadShafi/enterprise-ai-lab).
