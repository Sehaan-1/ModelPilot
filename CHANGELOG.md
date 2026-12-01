# Changelog

All notable changes to ModelPilot are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.5] - 2026-12-02

### Added
- **Control Plane & Model Registry** (`modelpilot/backend`): Self-hosted FastAPI server with SQLite (WAL mode) storage, task/model lifecycle management, artifact repository (`modelpilot://files/...`), and optional API key authentication (`MODELPILOT_SERVER_REQUIRE_AUTH`).
- **CLI & Python SDK** (`modelpilot/core`, `modelpilot/__main__.py`): `modelpilot` CLI and SDK (`Task`, `Model`, `InputModel`, `OutputModel`, `StorageManager`) with `joblib` auto-logging and S3/GCS/Azure storage backends.
- **Inference Service & Multi-Engine Serving** (`modelpilot/serving`, `modelpilot/engines`): Hot-reloaded per-model Python `preprocess` / `postprocess` hooks, gzip/deflate/br decoding, weighted canary routing, auto-update rollouts, classical ML (`scikit-learn`, `XGBoost`, `LightGBM`), NVIDIA Triton gRPC serving, and OpenAI-compatible LLM serving via vLLM.
- **Observability Pipeline** (`modelpilot/statistics`, `docker/`): Async Kafka telemetry streaming to a Prometheus exporter (`StatisticsController`) and pre-provisioned Grafana dashboard (`modelpilot-live-overview.json`).
- **Deployment & Examples** (`docker/`, `examples/`): CPU, GPU, Triton, and vLLM Docker Compose stacks plus 11 runnable examples.
- **CI/CD & Packaging** (`.github/workflows/`, `MANIFEST.in`, `setup.py`): Automated GitHub Actions `CI` test matrix (Python 3.10 & 3.11) and `Release` workflow publishing Python distributions (`.whl` / `.tar.gz` + SHA-256 checksums), GitHub Releases, and GHCR container images (`modelpilot-server`, `modelpilot-inference`, `modelpilot-statistics`).
