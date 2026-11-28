# Next steps: Object and Defect Detection

The core of this project is implemented and tested (see [Features and API](features.md)).
These are the production upgrades planned next:

- [ ] Train on the full public dataset (MVTec AD (defects), COCO subset) and publish metrics in the model card
- [ ] Target architecture at scale: Train in Python, serve in Java; dynamic batching, GPU/CPU fallback, edge build for mobile.
- [ ] Observability: OpenTelemetry traces, Grafana dashboards, load-test results
- [ ] Hardening: rate limiting, signed model artifacts, SBOM and signed releases
- [ ] Demo video and a hosted live demo

## Target stack

- PyTorch
- Ultralytics
- ONNX Runtime
- DJL
- OpenCV
- Triton (optional)
- MLflow
