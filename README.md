<div align="center">

# ModelPilot

**Model serving, made easy — a self-hosted AI & data platform for ML inference at scale**

*Control plane · model registry · multi-engine serving · canary rollouts · full observability*

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/Sehaan-1/ModelPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Sehaan-1/ModelPilot/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Sehaan-1/ModelPilot?color=brightgreen&logo=github)](https://github.com/Sehaan-1/ModelPilot/releases)
[![Release & Publish](https://github.com/Sehaan-1/ModelPilot/actions/workflows/release.yml/badge.svg)](https://github.com/Sehaan-1/ModelPilot/actions/workflows/release.yml)
[![Docker Compose](https://img.shields.io/badge/deploy-Docker%20Compose%20%C2%B7%20Kubernetes-2496ED?logo=docker&logoColor=white)](docker/)
[![Observability](https://img.shields.io/badge/observability-Prometheus%20%2B%20Grafana-E6522C?logo=prometheus&logoColor=white)](#model-monitoring-and-performance-metrics)
[![OpenAI-compatible](https://img.shields.io/badge/LLM%20serving-OpenAI--compatible%20API-412991?logo=openai&logoColor=white)](examples/vllm/readme.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#contributing)

</div>

---

## What is ModelPilot?

Shipping a model to production is the easy part. **Operating** it — rolling out new versions without downtime, splitting traffic for safe A/B experiments, knowing your latency P99 at 3 a.m. — is where teams burn their weekends.

ModelPilot is a self-hosted **model serving platform** that takes that operational weight off your shoulders. One Python package gives you a **control plane and model registry**, a **CLI and SDK** your ML engineers will actually enjoy, and **inference microservices** that hot-reload models and preprocessing code — no restarts, no YAML archaeology.

It serves classical ML (scikit-learn, XGBoost, LightGBM), deep learning (TensorFlow, PyTorch, ONNX via NVIDIA Triton), and **GenAI/LLM workloads through vLLM's OpenAI-compatible API** — on CPU or GPU, on Docker Compose or Kubernetes, on-prem or on AWS and other public clouds. Requests are routed, metered, and traced through a Kafka → Prometheus → Grafana observability pipeline, so **reliability and low latency** stay measurable, not aspirational.

- **For ML engineers:** `Task.init` + `joblib.dump` registers and uploads your model while you train. One CLI command puts it behind a versioned REST endpoint.
- **For platform engineers:** declarative services, online configuration, canary routing, auto-scaling hints, and metrics/logs/dashboards out of the box.
- **For everyone:** no vendor lock-in. It's Apache-2.0 open source, self-hosted, and backed by plain SQLite (WAL mode) and S3/GS/Azure object storage.

### Take it for a spin — one command and you're serving

```bash
cd docker && docker compose --env-file example.env -f compose.yaml up
```

That single command launches the full platform — ModelPilot Server, inference service, Kafka, statistics, Prometheus, and Grafana. The only prep (details in [Initial Setup](#initial-setup)): `pip3 install .`, create a serving service with `modelpilot create --name demo`, and put its UID into `MODELPILOT_TASK_ID` in `docker/example.env`. GPU and Triton variants are listed in [step 6](#initial-setup).

---

## Why ModelPilot?

| You get | In practice |
| --- | --- |
| **Easy to deploy & configure** | Built-in control plane & model registry (`modelpilot server`); sklearn/XGBoost/LightGBM, TensorFlow/PyTorch/ONNX via Triton, and LLM serving via vLLM; customizable per-model REST API pre/post-processing |
| **Flexible** | Online model and endpoint deployment — no service downtime; per-model standalone preprocessing/postprocessing Python code, hot-reloaded |
| **Scalable** | Multiple models per container, multiple models per service, fully isolated multi-service & multi-cluster topologies, load-based node auto-scaling |
| **Efficient** | Multi-container resource utilization, CPU & GPU nodes, auto-batching for DL models |
| **Progressive delivery** | Canary A/B routing with live weight updates; automatic model upgrades straight from the registry |
| **Observable by default** | Request counts, latency histograms, custom variable distributions, endpoint telemetry — streamed through Kafka into Prometheus & Grafana dashboards |
| **Programmable** | Python SDK (`Task`, `Model`, `InputModel`, `OutputModel`, `StorageManager`), REST API, and CLI for every workflow — automation-friendly and CI/CD-ready |

**Design principles:** *Modular · Scalable · Flexible · Customizable · Open Source*

---

## Architecture

![ModelPilot design diagram](docs/design_diagram.png)

*Architecture diagram: external HTTP(S) ingress into the 5-stage Inference Service pipeline, branching to CPU ML engines (`sklearn`/`xgboost`/`lightgbm`) or gRPC-backed GPU/LLM engines (`Triton`/`vLLM` + Sidecar Controller), streaming stats through Kafka → Statistics → Prometheus → Grafana, all coordinated by ModelPilot Server (`:8008`), Model Registry, Serving Session, CLI, and SDK.*

Three planes, cleanly separated: a **control plane** (ModelPilot Server + registry), a **serving plane** (inference microservices + engine containers), and an **observability plane** (Kafka, statistics, Prometheus, Grafana). The same system, as living mermaid diagrams:

```mermaid
flowchart TB
    subgraph CP["Control plane"]
        CLI["CLI & Python SDK<br/>(developer tooling)"]
        SRV["ModelPilot Server :8008<br/>control plane · model registry<br/>SQLite (WAL) · artifact store"]
        CLI -->|"configure · register · publish"| SRV
    end

    subgraph SP["Serving plane"]
        INF["Inference Service<br/>FastAPI · Uvicorn/Gunicorn<br/>pre/post-processing (hot-reloaded)"]
        CPU["CPU engines<br/>sklearn · XGBoost · LightGBM · custom"]
        GPU["GPU / LLM engines (gRPC)<br/>NVIDIA Triton · vLLM (OpenAI-compatible)"]
        INF --> CPU
        INF --> GPU
    end

    subgraph OP["Observability plane"]
        KAFKA[("Kafka")]
        STAT["Statistics Service :9999<br/>Prometheus exporter"]
        PROM[("Prometheus")]
        GRAF["Grafana dashboards :3000"]
        KAFKA --> STAT --> PROM --> GRAF
    end

    CLIENT["Client / application"] -->|"POST /serve/&lt;endpoint&gt;<br/>REST · OpenAI API · gzip"| INF
    SRV <-->|"poll: config, endpoints,<br/>model versions (no restarts)"| INF
    INF -.->|"async stats: latency,<br/>counts, custom vars"| KAFKA
```

Every inference request flows through a small, explicit pipeline — which is exactly what makes it easy to reason about, secure, and meter:

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant GW as Inference Service
    participant ENG as Engine (sklearn / Triton / vLLM)
    participant OB as Observability (Kafka / Statistics / Prometheus)

    Client->>GW: POST /serve/model/1 (JSON, gzip, or OpenAI API)
    GW->>GW: auth check · gzip/deflate/br decode
    GW->>GW: canary routing (weighted A/B) → resolve endpoint
    GW->>GW: preprocess() — per-model Python, hot-reloaded
    GW->>ENG: inference (low-latency, in-memory model)
    ENG-->>GW: predictions
    GW->>GW: postprocess()
    GW-->>Client: 200 OK {"y": [...]}
    GW-)OB: async metrics (latency, count, custom vars)
```

Model upgrades are first-class citizens: publish in the registry and the serving plane rolls forward by itself — with canary safety if you want it.

```mermaid
flowchart LR
    DS["ML engineer<br/>trains &amp; registers model"] -->|"Task.init + joblib.dump<br/>or model upload"| REG["Model Registry"]
    REG -->|"publish / tag"| AUTO["Auto-update controller<br/>(polls registry)"]
    AUTO -->|"assigns next version"| EP["New endpoint model/N+1<br/>hot-deployed, zero downtime"]
    EP -.->|"optional"| CAN["Canary endpoint<br/>10% → new · 90% → old"]

    style CAN fill:#1f6f43,stroke:#3fb950,color:#fff
```

---

## Installation

### Prerequisites

- **ModelPilot Server** — built-in FastAPI control plane, model registry, task store, and artifact repository (`modelpilot server` or the `modelpilot-server` container)
- **Docker / Kubernetes** — for the inference, engine, and monitoring containers
- **CLI / Python SDK** — configuration, training auto-logging, and model deployment interface

### Initial Setup

1. **Install the package and CLI** from a checkout of this repository (or directly from a [GitHub Release](https://github.com/Sehaan-1/ModelPilot/releases)):
   ```bash
   pip3 install .
   ```
   Or install a prebuilt release wheel without cloning first:
   ```bash
   pip3 install https://github.com/Sehaan-1/ModelPilot/releases/download/v1.3.5/modelpilot-1.3.5-py3-none-any.whl
   ```
   Prebuilt container images are also published to GitHub Container Registry (`ghcr.io/sehaan-1/modelpilot-server`, `ghcr.io/sehaan-1/modelpilot-inference`, `ghcr.io/sehaan-1/modelpilot-statistics`). See [CHANGELOG.md](CHANGELOG.md) for release notes.
   The core install covers the CLI/SDK, the ModelPilot Server, and the statistics service. Optional extras provide the inference-side dependencies:
   - `pip3 install ".[serving]"` — full serving stack (as used by the serving Docker images)
   - `pip3 install ".[triton]"` — Triton Inference Server engine client
   - `pip3 install ".[vllm]"` — vLLM engine (GPU)
   - `pip3 install ".[statistics]"` — statistics collection service

2. **Start the ModelPilot Server** locally (or run it inside Docker Compose via `modelpilot-server`):
   ```bash
   modelpilot server --host 0.0.0.0 --port 8008 --data-dir ~/.modelpilot/server
   ```

3. **Point the CLI/SDK at it** (optional with the default `http://localhost:8008`; settings can also live in `~/modelpilot.conf`, HOCON format):
   ```bash
   export MODELPILOT_API_HOST="http://localhost:8008"
   export MODELPILOT_FILES_HOST="http://localhost:8008"
   export MODELPILOT_WEB_HOST="http://localhost:8008"
   ```

4. **Create a Serving Service:**
   ```bash
   modelpilot create --name "serving example"
   ```
   The new serving service UID is printed (`New Serving Service created: id=<serving_service_id>`) — write it down.

5. **Configure the stack** — edit the environment file (`docker/example.env`) with your server host and Serving Service UID:
   ```bash
   MODELPILOT_WEB_HOST="http://modelpilot-server:8008"
   MODELPILOT_API_HOST="http://modelpilot-server:8008"
   MODELPILOT_FILES_HOST="http://modelpilot-server:8008"
   MODELPILOT_API_ACCESS_KEY=""
   MODELPILOT_API_SECRET_KEY=""
   MODELPILOT_TASK_ID="<serving_service_id_here>"
   ```

6. **Launch the full platform** (`modelpilot-server`, `modelpilot-inference`, `kafka`, `modelpilot-statistics`, `prometheus`, `grafana`):
   ```bash
   cd docker && docker compose --env-file example.env -f compose.yaml up
   ```
   On a GPU instance:
   ```bash
   cd docker && docker compose --env-file example.env -f compose-gpu.yaml up
   ```
   With Triton support (Keras/PyTorch/ONNX etc.):
   ```bash
   cd docker && docker compose --env-file example.env -f compose-triton.yaml up
   ```
   GPU **and** Triton:
   ```bash
   cd docker && docker compose --env-file example.env -f compose-triton-gpu.yaml up
   ```

> **Notice**: Any model registered with the `"triton"` engine runs pre/post-processing in the `modelpilot-inference` container and executes model inference on the `modelpilot-triton` container.

### Optional: advanced setup — S3/GS/Azure & authentication

To let inference containers download models from object storage, add the credentials to `docker/example.env`:

```bash
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
AWS_DEFAULT_REGION

GOOGLE_APPLICATION_CREDENTIALS

AZURE_STORAGE_ACCOUNT
AZURE_STORAGE_KEY
```

To require API key headers (`X-ModelPilot-Access-Key` / `X-ModelPilot-Secret-Key`) on `modelpilot-server`, set `MODELPILOT_SERVER_REQUIRE_AUTH=1` alongside `MODELPILOT_API_ACCESS_KEY` and `MODELPILOT_API_SECRET_KEY`. With auth required but no credential pair configured, the server fails closed (401) — set both keys explicitly.

---

## Core concepts

| Concept | What it is |
| --- | --- |
| **ModelPilot Server** | Self-hosted FastAPI control plane, model registry, task metadata store, and artifact blob storage (`modelpilot://files/...`) |
| **CLI & Python SDK** | Configuration interface and SDK (`Task`, `Model`, `InputModel`, `OutputModel`, `StorageManager`) for training registration and online model updates |
| **Serving Service Task** | Control-plane object storing configuration for all endpoints; supports multiple isolated serving instances |
| **Inference Services** | FastAPI/Uvicorn/Gunicorn microservices performing model pre/post-processing and CPU ML inference |
| **Serving Engine Services** | Inference engine containers (NVIDIA Triton, vLLM) used by Inference Services for GPU/LLM inference |
| **Statistics Service** | Per-service Kafka consumer aggregating serving and custom-variable metrics for Prometheus |
| **Time-series DB** | Prometheus scraping the Statistics Service exporter |
| **Dashboards** | Grafana dashboards visualizing request latency, throughput, and feature/prediction distributions |

---

## Daily workflows

### Deploy a toy model (scikit-learn)

1. **Train the toy model:**
   - Create a Python virtual environment
   - `pip3 install -r examples/sklearn/requirements.txt`
   - `python3 examples/sklearn/train_model.py`
   - The model is automatically registered and uploaded to the ModelPilot Server via `Task.init` + `joblib.dump`. (For manual registration, see [below](#registering--deploying-new-models-manually).)
2. **Register the model on the Serving Service:**
   ```bash
   modelpilot --id <service_id> model add --engine sklearn --endpoint "test_model_sklearn" --preprocess "examples/sklearn/preprocess.py" --name "train sklearn model - sklearn-model" --project "serving examples"
   ```
   **Notice**: the preprocessing Python code is packaged and uploaded to the Serving Service, then fetched and hot-reloaded by inference containers.
3. **Run the inference container** (or reuse the Docker Compose stack):
   - Customize the container [Dockerfile](modelpilot/serving/Dockerfile) if needed
   - Build: `docker build --tag modelpilot-inference:latest -f modelpilot/serving/Dockerfile .`
   - Run: `docker run -v ~/modelpilot.conf:/root/modelpilot.conf -p 8080:8080 -e MODELPILOT_TASK_ID=<service_id> -e MODELPILOT_POLL_FREQ=5 modelpilot-inference:latest`
4. **Call the endpoint:**
   ```bash
   curl -X POST "http://127.0.0.1:8080/serve/test_model_sklearn" -H "accept: application/json" -H "Content-Type: application/json" -d '{"x0": 1, "x1": 2}'
   ```

**Notice**: once an inference container is running, new endpoints added with `modelpilot` are picked up automatically on the next polling interval (`MODELPILOT_POLL_FREQ`). On the first request to a newly loaded endpoint, the worker downloads and caches the model artifact and preprocessing module; subsequent requests execute directly from memory.

### Registering & deploying new models manually

Upload an existing model file into the registry via the ModelPilot Server REST API, the Python SDK (`OutputModel`), or the CLI:

```bash
# upload + register a local model file (examples/sklearn/sklearn-model.pkl)
modelpilot --id <service_id> model upload --name "manual sklearn model" --project "serving examples" --framework "scikit-learn" --path examples/sklearn/sklearn-model.pkl
```

- The CLI prints the UID of the newly registered model.
- Query models at any time via `GET /models` on ModelPilot Server or `Model.query_models(...)` in Python.
- Register an endpoint referencing the uploaded model:
  ```bash
  modelpilot --id <service_id> model add --engine sklearn --endpoint "test_model_sklearn" --preprocess "examples/sklearn/preprocess.py" --model-id <newly_created_model_id_here>
  ```

**Notice**: you can also specify an external storage destination such as `--destination="s3://bucket/folder"`, `gs://bucket/folder`, or `azure://bucket/folder`.

### Automatic model deployment

ModelPilot connects deployment directly to the model registry: when auto-deploy is configured, new model versions roll out as soon as you publish or tag a model.

1. Configure auto-update on the Serving Service:
   ```bash
   modelpilot --id <service_id> model auto-update --engine sklearn --endpoint "test_model_sklearn_auto" --preprocess "examples/sklearn/preprocess.py" --name "train sklearn model - sklearn-model" --project "serving examples" --max-versions 2
   ```
2. Deploy the inference container (if not already running).
3. Publish a model via REST (`POST /models/{model_id}/publish`) or the SDK:
   ```python
   from modelpilot import Model
   Model(model_id="unique_model_id_here").publish()
   ```
4. The newly published model becomes available at endpoint version `1`:
   ```bash
   curl -X POST "http://127.0.0.1:8080/serve/test_model_sklearn_auto/1" -H "accept: application/json" -H "Content-Type: application/json" -d '{"x0": 1, "x1": 2}'
   ```

### Canary endpoints (A/B testing)

Canary endpoints distribute traffic across target endpoints by weight — the bread and butter of safe experimentation:

```bash
modelpilot --id <service_id> model canary --endpoint "test_model_sklearn_canary" --weights 0.1 0.9 --input-endpoints test_model_sklearn/2 test_model_sklearn/1
```

Requests to `/serve/test_model_sklearn_canary` route 90% to `test_model_sklearn/1` and 10% to `test_model_sklearn/2`. Weights are validated up front (count must match endpoints, all positive) — a misconfigured canary fails fast instead of silently 404ing.

Prefer a dynamic split across the latest deployed versions? Use a prefix:

```bash
modelpilot --id <service_id> model canary --endpoint "test_model_sklearn_canary" --weights 0.1 0.9 --input-endpoint-prefix test_model_sklearn/
```

Full example:

1. Add two endpoints:
   ```bash
   modelpilot --id <service_id> model add --engine sklearn --endpoint "test_model_sklearn" --preprocess "examples/sklearn/preprocess.py" --name "train sklearn model - sklearn-model" --version 1 --project "serving examples"
   modelpilot --id <service_id> model add --engine sklearn --endpoint "test_model_sklearn" --preprocess "examples/sklearn/preprocess.py" --name "train sklearn model - sklearn-model" --version 2 --project "serving examples"
   ```
2. Add the canary endpoint:
   ```bash
   modelpilot --id <service_id> model canary --endpoint "test_model_sklearn_canary" --weights 0.1 0.9 --input-endpoints test_model_sklearn/2 test_model_sklearn/1
   ```
3. Test it:
   ```bash
   curl -X POST "http://127.0.0.1:8080/serve/test_model_sklearn_canary" -H "accept: application/json" -H "Content-Type: application/json" -d '{"x0": 1, "x1": 2}'
   ```

---

## Model monitoring and performance metrics

![Grafana Screenshot](docs/grafana_screenshot.png)

*The **ModelPilot Live Serving Overview** Grafana dashboard: total inference requests, request rate, statistics exporter status (`UP`), exporter memory, per-minute traffic, latency bucket activity, heatmaps for request latency and input feature `x0` distribution, and bar gauges for prediction (`y`) and feature (`x0`) buckets.*

ModelPilot instances emit request counts, latency, and custom statistics via Kafka (`modelpilot_inference_stats`) to the Statistics Service, which exports them to Prometheus for Grafana dashboards. The default Docker Compose stack ships Prometheus and Grafana preconfigured with `docker/prometheus.yml`, `docker/datasource.yml`, `docker/dashboards.yml`, and the default dashboard [docker/dashboards/modelpilot-live-overview.json](docker/dashboards/modelpilot-live-overview.json).

Register custom variable histograms, counters, gauges, and enums per endpoint:

```bash
modelpilot --id <serving_service_id_here> metrics add --endpoint test_model_sklearn --variable-scalar x0=-10,-5,0,5,10 x1=-10,-5,0,5,10 y=0,0.5,1
```

Also available: time-series values (`--variable-value x2`), discrete results (`--variable-enum animal=cat,dog,sheep`), prefix matching (`--endpoint "test_model_sklearn/*"`), and fully custom metrics emitted from `preprocess`/`postprocess` via `collect_custom_statistics_fn({'new_var': 1.337})` (see `modelpilot/preprocess/preprocess_template.py`).

**Open the pre-provisioned Grafana dashboard:**

- Browse to `http://localhost:3000`
- Log in with `admin` / `admin`
- Grafana opens directly on **ModelPilot Live Serving Overview** (`/d/modelpilot-live-overview/modelpilot-live-serving-overview`), preconfigured with the `Prometheus` data source
- Use the **Endpoint** dropdown (defaults to `test_model_sklearn`) or edit panels to inspect other endpoints and custom variables (`<endpoint>:_count_total`, `<endpoint>:_latency_bucket`, `<endpoint>:x0_bucket`, `<endpoint>:y_bucket`)

> **Notice**: by default 100% of serving requests log metrics. To sample a fraction, set `MODELPILOT_DEFAULT_METRIC_LOG_FREQ` (e.g. `0.2` for 20%), pass `--metric-log-freq` to `modelpilot config`, or `--log-freq` per endpoint via `modelpilot metrics add`.

---

## Configuration reference

Configuration lives in `~/modelpilot.conf` (HOCON) and environment variables with the `MODELPILOT_` prefix. The most useful knobs:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODELPILOT_API_HOST` / `MODELPILOT_WEB_HOST` / `MODELPILOT_FILES_HOST` | ModelPilot Server endpoints for CLI/SDK | `http://localhost:8008` |
| `MODELPILOT_API_ACCESS_KEY` / `MODELPILOT_API_SECRET_KEY` | API credentials (sent as `X-ModelPilot-*` headers) | unset |
| `MODELPILOT_SERVER_REQUIRE_AUTH` | Require API keys on the server (`1`); fails closed if keys are unconfigured | `0` |
| `MODELPILOT_SERVER_HOST` / `MODELPILOT_SERVER_PORT` | Server listen address | `0.0.0.0` / `8008` |
| `MODELPILOT_DATA_DIR` | SQLite DB + artifact storage directory | `~/.modelpilot/data` |
| `MODELPILOT_TASK_ID` | Serving Service the inference container belongs to | — |
| `MODELPILOT_POLL_FREQ` | Config/model sync interval (seconds) | `5` |
| `MODELPILOT_DEFAULT_METRIC_LOG_FREQ` | Global request-metrics sampling (0.0–1.0) | `1.0` |
| `MODELPILOT_DEFAULT_KAFKA_SERVE_URL` | Kafka bootstrap for stats | unset |
| `MODELPILOT_VLLM_METRICS_PORT` | Prometheus port of the vLLM engine | `8003` |
| `VLLM_ENGINE_ARGS` | JSON object of vLLM `AsyncEngineArgs` kwargs | `{}` |
| `MODELPILOT_EXTRA_PYTHON_PACKAGES` | Extra pip packages installed into inference containers | unset |

---

## Model serving examples

Eleven ready-to-run examples, each with its own README, training script, and preprocessing module:

| Category | Example | Dataset / workload |
| --- | --- | --- |
| Classical ML | [scikit-learn](examples/sklearn/readme.md) | Random data |
| Classical ML | [scikit-learn ensemble](examples/ensemble/readme.md) | Random data |
| Gradient boosting | [XGBoost](examples/xgboost/readme.md) | Iris dataset |
| Gradient boosting | [LightGBM](examples/lightgbm/readme.md) | Iris dataset |
| Deep learning | [PyTorch](examples/pytorch/readme.md) | MNIST digits |
| Deep learning | [TensorFlow / Keras](examples/keras/readme.md) | MNIST digits |
| Multi-model | [Pipeline (sync)](examples/pipeline/readme.md) | Chained models |
| Multi-model | [Pipeline (async)](examples/pipeline/async_preprocess.py) | Chained models |
| NLP | [Hugging Face + Triton](examples/huggingface/readme.md) | Transformer |
| LLM / GenAI | [vLLM — OpenAI-compatible API](examples/vllm/readme.md) | LLM serving |
| Custom | [Bring your own model](examples/custom/readme.md) | Custom data |

## Contributing

**PRs are always welcomed** — code reviews, design discussions, and documentation improvements included. The test suite (`pytest tests/`, 128 tests) covers the SDK, backend, serving controller, statistics pipeline, CLI, and a live end-to-end sklearn/canary flow.
