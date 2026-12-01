# Deploy vLLM model

## The vLLM endpoint contract

A vLLM endpoint has **two required pieces of configuration**, enforced with a clear
error at endpoint creation time (see `VllmPreprocessRequest`):

### 1. `Preprocess.load()` must return the engine settings dictionary

Your preprocessing class (e.g. [preprocess.py](preprocess.py)) must implement
`load()` returning a `dict` with **both** of these keys:

| Key | Contents |
| --- | --- |
| `"vllm_model_config"` | Serving configuration: `lora_modules`, `prompt_adapters`, `response_role`, `chat_template`, `return_tokens_as_token_ids`, `max_log_len`, ... |
| `"chat_settings"` | Chat behavior: `reasoning_parser`, `tool_parser`, `enable_auto_tools`, `expand_tools_even_if_tool_choice_none`, `enable_prompt_tokens_details`, `enable_force_include_usage`, `chat_template_content_format`, ... |

If `load()` is missing, returns a non-dict, or the dict is missing either key,
endpoint initialization fails immediately with a `ValueError` naming the problem
(no silent `TypeError` deep inside the engine). Copy [preprocess.py](preprocess.py)
as a starting point — its defaults are a valid minimal configuration.

### 2. `VLLM_ENGINE_ARGS` environment variable (engine arguments)

vLLM engine-level arguments are passed as a **JSON object** in the
`VLLM_ENGINE_ARGS` environment variable of the `modelpilot-inference` container.
They are forwarded verbatim as keyword arguments to vLLM's `AsyncEngineArgs`.

```bash
VLLM_ENGINE_ARGS='{"disable_log_requests":true,"disable_log_stats":false,"gpu_memory_utilization":0.95,"enforce_eager":true}'
```

- Defaults to `{}` (vLLM defaults) when unset — most deployments will want to set
  at least `gpu_memory_utilization`, `dtype`, `max_model_len`, or tensor-parallel
  options for their GPU/model combination.
- Invalid JSON or a non-object value aborts engine startup with a clear error.
- See the default in [docker/compose-vllm-gpu.yaml](../../docker/compose-vllm-gpu.yaml)
  (also overridable via the shell environment, e.g. an `.env` file).

### Metrics: `MODELPILOT_VLLM_METRICS_PORT`

The vLLM engine exposes its Prometheus metrics on a dedicated port, configurable
via `MODELPILOT_VLLM_METRICS_PORT` (default **8003**, distinct from vLLM's own
port 8000 and the statistics service port 9999). The `vllm` scrape job in
[docker/prometheus.yml](../../docker/prometheus.yml) targets this port. All vLLM
metrics carry the `vllm:` prefix.

## Setting up the serving service

1. Create serving Service: `modelpilot create --name "serving example"` (write down the service ID)

2. Add vLLM engine parameters in the `VLLM_ENGINE_ARGS` variable as done in
   [docker/compose-vllm-gpu.yaml](../../docker/compose-vllm-gpu.yaml). Make sure to add any
   required additional packages (for your custom model) to
   [requirements.txt](/modelpilot/serving/requirements.txt) or the compose file
   (as an environment variable of the `modelpilot-inference` container), for example:
   `MODELPILOT_EXTRA_PYTHON_PACKAGES="vllm==0.10.0 prometheus_client==0.21.1"`

3. Create model endpoint:
    ```
    modelpilot --id <service_id> model add --model-id <model_id> --engine vllm --endpoint "test_vllm" --preprocess "examples/vllm/preprocess.py"
    ```

4. If you already have the `modelpilot` docker-compose running, it might take a minute or two
   to sync with the new endpoint. To run docker-compose, see
   [docker-compose instructions](/README.md#nail_care-initial-setup), p. 8
   (use [compose-vllm-gpu.yaml](../../docker/compose-vllm-gpu.yaml) for vLLM on GPU and
   [compose.yaml](../../docker/compose.yaml) otherwise)

5. Test the new endpoint (the first call triggers the model pull, so it might take
   longer; from there on it's all in memory):

    ```bash
    python examples/vllm/test_openai_api.py
    ```

    **Available routes** (OpenAI-compatible, served under `/serve/openai`):

    + /v1/completions
    + /v1/chat/completions
    + /v1/models
    + /v1/audio/transcriptions
    + /v1/audio/translations
    + /v1/embeddings
    + /pooling
    + /classify
    + /score
    + /rerank

    see [test_openai_api.py](test_openai_api.py) for more information.

6. Check metrics using Grafana (select Prometheus as the data source; all vLLM
   metrics have the `vllm:` prefix and are scraped from `MODELPILOT_VLLM_METRICS_PORT`).
   For more information, see
   [Model monitoring and performance metrics](/README.md#bar_chart-model-monitoring-and-performance-metrics-bell)

## Calling the endpoint from a custom preprocess class

If you want to use the `send_request` method from another preprocess class, pass
`"completions"` or `"chat/completions"` as the entrypoint (and the model name as
part of the `data` parameter), for non-streaming requests:

```python
prompt = "Hi there, goodman!"
result = self.send_request(
    endpoint="chat/completions",
    version=None,
    data={
        "model": "test_vllm",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt},
        ],
    },
)
answer = result.choices[0].message.content
```

Alternatively, call the OpenAI-compatible API directly with an OpenAI client
(pointed at `http://<serving-host>:8080/serve/openai/v1`), as in
[test_openai_api.py](test_openai_api.py).
