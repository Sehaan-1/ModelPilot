"""Unit tests for the vLLM engine startup guards.

These run without vllm installed: the guards under test execute before any
vllm import/engine construction takes place.
"""
import socket

import pytest

from modelpilot.serving import preprocess_service
from modelpilot.serving.endpoints import ModelEndpoint


def test_vllm_engine_args_env_parsing(monkeypatch):
    parse = preprocess_service.VllmEngine._parse_engine_args_env

    # unset env var defaults to an empty dict (vLLM defaults apply)
    monkeypatch.delenv("VLLM_ENGINE_ARGS", raising=False)
    assert parse() == {}

    # valid JSON object
    monkeypatch.setenv("VLLM_ENGINE_ARGS", '{"dtype": "float16", "gpu_memory_utilization": 0.9}')
    assert parse() == {"dtype": "float16", "gpu_memory_utilization": 0.9}

    # single-quote wrapped value (e.g. docker-compose YAML env entries) is tolerated
    monkeypatch.setenv("VLLM_ENGINE_ARGS", '\'{"dtype": "float16"}\'')
    assert parse() == {"dtype": "float16"}

    # invalid JSON raises a clear error naming the env var
    monkeypatch.setenv("VLLM_ENGINE_ARGS", "not-json{")
    with pytest.raises(ValueError, match="VLLM_ENGINE_ARGS is not a valid JSON object"):
        parse()

    # valid JSON but not an object raises a clear error
    monkeypatch.setenv("VLLM_ENGINE_ARGS", "[1, 2]")
    with pytest.raises(ValueError, match="VLLM_ENGINE_ARGS must be a JSON object"):
        parse()


def _make_vllm_endpoint():
    return ModelEndpoint(engine_type="vllm", serving_url="mymodel", version="1")


def test_vllm_preprocess_requires_load_dict(monkeypatch):
    endpoint = _make_vllm_endpoint()

    # no preprocess class at all -> load() never ran -> clear error instead of `**None` TypeError
    with pytest.raises(ValueError, match=r"is Preprocess\.load\(\) defined\?"):
        preprocess_service.VllmPreprocessRequest(model_endpoint=endpoint, task=None)

    # load() returning a non-dict -> clear error naming the actual type
    def fake_init_not_dict(self, model_endpoint, task=None):
        self._model = "not-a-dict"

    monkeypatch.setattr(preprocess_service.BasePreprocessRequest, "__init__", fake_init_not_dict)
    with pytest.raises(ValueError, match="got str"):
        preprocess_service.VllmPreprocessRequest(model_endpoint=endpoint, task=None)

    # load() returning a dict missing required keys -> clear error naming them
    def fake_init_missing_keys(self, model_endpoint, task=None):
        self._model = {"vllm_model_config": {}}

    monkeypatch.setattr(preprocess_service.BasePreprocessRequest, "__init__", fake_init_missing_keys)
    with pytest.raises(ValueError, match="missing required.*chat_settings"):
        preprocess_service.VllmPreprocessRequest(model_endpoint=endpoint, task=None)


def test_vllm_preprocess_valid_load_dict_reaches_engine(monkeypatch):
    engine_settings = {
        "vllm_model_config": {"max_log_len": None, "chat_template": None},
        "chat_settings": {"reasoning_parser": None},
    }

    class _FakePreprocess:
        pass

    def fake_init(self, model_endpoint, task=None):
        self.model_endpoint = model_endpoint
        self._model = dict(engine_settings)
        self._preprocess = _FakePreprocess()

    monkeypatch.setattr(preprocess_service.BasePreprocessRequest, "__init__", fake_init)

    class _FakeVllmEngine:
        instance = None

        def __init__(self):
            _FakeVllmEngine.instance = self
            self.loaded = None

        def load_engine(self, **kwargs):
            self.loaded = kwargs

    monkeypatch.setattr(preprocess_service, "VllmEngine", _FakeVllmEngine)

    endpoint = _make_vllm_endpoint()
    preprocess_service.VllmPreprocessRequest(model_endpoint=endpoint, task=None)

    loaded = _FakeVllmEngine.instance.loaded
    assert loaded is not None
    assert loaded["name"] == "mymodel"
    assert loaded["vllm_model_config"] == engine_settings["vllm_model_config"]
    assert loaded["chat_settings"] == engine_settings["chat_settings"]


def _record_metrics_server(monkeypatch):
    """Replace prometheus_client.start_http_server with a recorder; return the calls list."""
    import prometheus_client
    calls = []
    monkeypatch.setattr(prometheus_client, "start_http_server", lambda port: calls.append(port))
    return calls


def test_vllm_metrics_server_default_port(monkeypatch):
    monkeypatch.delenv("MODELPILOT_VLLM_METRICS_PORT", raising=False)
    calls = _record_metrics_server(monkeypatch)
    preprocess_service.VllmEngine._start_metrics_server()
    # dedicated default port: not 8000 (vLLM's own API/metrics) and not 9999 (stats service)
    assert calls == [8003]


def test_vllm_metrics_server_port_env_override(monkeypatch):
    monkeypatch.setenv("MODELPILOT_VLLM_METRICS_PORT", "8123")
    calls = _record_metrics_server(monkeypatch)
    preprocess_service.VllmEngine._start_metrics_server()
    assert calls == [8123]


def test_vllm_metrics_server_invalid_port_falls_back(monkeypatch):
    monkeypatch.setenv("MODELPILOT_VLLM_METRICS_PORT", "not-a-port")
    calls = _record_metrics_server(monkeypatch)
    preprocess_service.VllmEngine._start_metrics_server()
    assert calls == [8003]


def test_vllm_metrics_server_skips_already_bound_port(monkeypatch):
    calls = _record_metrics_server(monkeypatch)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        monkeypatch.setenv("MODELPILOT_VLLM_METRICS_PORT", str(port))
        preprocess_service.VllmEngine._start_metrics_server()
    assert calls == []


def test_vllm_metrics_server_bind_failure_is_not_fatal(monkeypatch, capsys):
    import prometheus_client

    def failing_start(port):
        raise OSError("Address already in use")

    monkeypatch.setattr(prometheus_client, "start_http_server", failing_start)
    monkeypatch.delenv("MODELPILOT_VLLM_METRICS_PORT", raising=False)
    # must not raise - a metrics endpoint failure must not take down engine startup
    preprocess_service.VllmEngine._start_metrics_server()
    assert "could not start vLLM Prometheus metrics endpoint" in capsys.readouterr().out
