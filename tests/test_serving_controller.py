"""Tests for the serving controller (ModelRequestProcessor) routing logic.

Covers endpoint URL normalization, canary routing (_process_canary sampling and
_update_canary_lookup route construction), monitored-model auto-update syncing
(_sync_monitored_models), and metric-logging endpoint resolution
(_sync_metric_logging). Validation-only canary cases live in
tests/test_canary_validation.py.
"""
import numpy as np
import pytest

from modelpilot import OutputModel, Task
from modelpilot.serving.endpoints import CanaryEP, EndpointMetricLogging, ModelEndpoint, ModelMonitoring
from modelpilot.serving.model_request_processor import ModelRequestProcessor


class _FakeLogger:
    def report_text(self, *args, **kwargs):
        pass


class _FakeTask:
    """Minimal stand-in for the control-plane Task (records what gets persisted)."""

    id = "fake-task"

    def __init__(self):
        self.configurations = {}
        self.input_models = {}

    def get_logger(self):
        return _FakeLogger()

    def set_configuration_object(self, name, config_dict=None, **_):
        self.configurations[name] = config_dict

    def set_input_model(self, model_id, name, **_):
        self.input_models[name] = model_id

    def delete_input_models(self, names):
        for n in names:
            self.input_models.pop(n, None)


def _make_processor(endpoints=(), monitored=None, versions=None, monitored_endpoints=None, update_request=True):
    # bypass __init__ (requires a control plane Task); only the state maps are needed
    proc = ModelRequestProcessor.__new__(ModelRequestProcessor)
    proc._endpoints = {url: object() for url in endpoints}
    proc._model_monitoring = monitored or {}
    proc._model_monitoring_versions = versions or {}
    proc._model_monitoring_endpoints = monitored_endpoints or {}
    proc._model_monitoring_update_request = update_request
    proc._canary_endpoints = {}
    proc._canary_route = {}
    proc._metric_logging = {}
    proc._endpoint_metric_logging = {}
    proc._task = _FakeTask()
    proc._instance_task = None
    return proc


def _monitoring(base_url="mymodel", **kwargs):
    kwargs.setdefault("engine_type", "sklearn")
    kwargs.setdefault("monitor_project", "Mon")
    return ModelMonitoring(base_serving_url=base_url, **kwargs)


def _endpoint(url, model_id, version):
    return ModelEndpoint(engine_type="sklearn", serving_url=url, model_id=model_id, version=version)


# ---------------------------------------------------------------------------
# URL normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endpoint,version,expected", [
    ("model", None, "model"),
    ("model/", None, "model"),
    ("model", "1", "model/1"),
    ("model/", "1", "model/1"),
    ("model", "", "model"),
])
def test_normalize_endpoint_url(endpoint, version, expected):
    assert ModelRequestProcessor._normalize_endpoint_url(endpoint, version) == expected


# ---------------------------------------------------------------------------
# Canary routing
# ---------------------------------------------------------------------------

def test_process_canary_returns_none_for_unknown_url():
    proc = _make_processor()
    assert proc._process_canary("nope") is None


def test_process_canary_single_endpoint_is_deterministic():
    proc = _make_processor()
    proc._canary_route = {"c": {"endpoints": ["m/1"], "weights": [1.0]}}
    assert {proc._process_canary("c") for _ in range(20)} == {"m/1"}


def test_process_canary_follows_weights():
    np.random.seed(42)
    proc = _make_processor()
    proc._canary_route = {"c": {"endpoints": ["m/1", "m/2"], "weights": [0.8, 0.2]}}
    draws = [proc._process_canary("c") for _ in range(2000)]
    assert set(draws) == {"m/1", "m/2"}
    count_m1 = draws.count("m/1")
    assert abs(count_m1 - 1600) < 120  # expected 1600 +/- ~6 sigma


def test_update_canary_lookup_fixed_endpoints_preserve_order():
    # fixed endpoint lists keep the given order (weights align by position, not by sorting)
    proc = _make_processor(endpoints=("m/1", "m/2"))
    proc._canary_endpoints = {
        "c": CanaryEP(endpoint="c", weights=[3.0, 1.0], load_endpoints=["m/2", "m/1"])
    }
    proc._update_canary_lookup()
    route = proc._canary_route["c"]
    assert route["endpoints"] == ["m/2", "m/1"]
    assert route["weights"] == pytest.approx([0.75, 0.25])


def test_update_canary_lookup_prefix_truncates_to_shorter_side():
    # fewer weights than matching endpoints: keep only the latest len(weights) endpoints
    proc = _make_processor(endpoints=("m/1", "m/2", "m/3"))
    proc._canary_endpoints = {"c": CanaryEP(endpoint="c", weights=[2.0], load_endpoint_prefix="m")}
    proc._update_canary_lookup()
    assert proc._canary_route["c"] == {"endpoints": ["m/3"], "weights": [1.0]}

    # more weights than matching endpoints: weights are truncated (and renormalized)
    proc = _make_processor(endpoints=("m/1", "m/2"))
    proc._canary_endpoints = {"c": CanaryEP(endpoint="c", weights=[1.0, 1.0, 3.0], load_endpoint_prefix="m")}
    proc._update_canary_lookup()
    route = proc._canary_route["c"]
    assert route["endpoints"] == ["m/2", "m/1"]
    assert route["weights"] == pytest.approx([0.5, 0.5])


def test_canary_route_from_normalized_weights_samples():
    np.random.seed(7)
    proc = _make_processor(endpoints=("m/1", "m/2"))
    proc._canary_endpoints = {"c": CanaryEP(endpoint="c", weights=[3.0, 1.0], load_endpoints=["m/1", "m/2"])}
    proc._update_canary_lookup()
    draws = [proc._process_canary("c") for _ in range(1000)]
    assert abs(draws.count("m/1") - 750) < 100


# ---------------------------------------------------------------------------
# _sync_monitored_models
# ---------------------------------------------------------------------------

def test_sync_monitored_models_noop_without_update_request():
    proc = _make_processor(versions={"mymodel": {1: "model-a"}}, update_request=False)
    assert proc._sync_monitored_models() is False
    assert proc._model_monitoring_endpoints == {}
    assert proc._task.configurations == {}


def test_sync_monitored_models_adds_new_endpoints():
    mon = _monitoring(input_name=["i0"], input_type=["float32"])
    proc = _make_processor(
        monitored={"mymodel": mon},
        versions={"mymodel": {1: "model-a", 2: "model-b"}},
    )
    assert proc._sync_monitored_models() is True

    eps = proc._model_monitoring_endpoints
    assert set(eps) == {"mymodel/1", "mymodel/2"}
    ep = eps["mymodel/2"]
    # endpoint config is propagated from the ModelMonitoring definition
    assert ep.engine_type == "sklearn"
    assert ep.input_name == ["i0"]
    assert ep.input_type == ["float32"]
    assert ep.model_id == "model-b"
    assert ep.version == "2"

    # persisted on the control task and registered as input models
    assert proc._task.configurations["model_monitoring_eps"]["mymodel/2"]["engine_type"] == "sklearn"
    # input models are registered under the endpoint base url (same convention as add_endpoint),
    # so the newest version wins the shared entry
    assert proc._task.input_models == {"mymodel": "model-b"}
    # update request flag is consumed
    assert proc._model_monitoring_update_request is False


def test_sync_monitored_models_removes_dropped_versions():
    proc = _make_processor(
        monitored={"mymodel": _monitoring()},
        versions={"mymodel": {2: "model-b"}},
        monitored_endpoints={"mymodel/1": _endpoint("mymodel/1", "model-a", "1")},
    )
    assert proc._sync_monitored_models() is True
    assert set(proc._model_monitoring_endpoints) == {"mymodel/2"}
    assert proc._model_monitoring_endpoints["mymodel/2"].model_id == "model-b"


def test_sync_monitored_models_unmonitored_base_url_is_cleaned_up():
    proc = _make_processor(
        monitored={},
        versions={},  # nothing monitored anymore
        monitored_endpoints={"mymodel/1": _endpoint("mymodel/1", "model-a", "1")},
    )
    assert proc._sync_monitored_models() is True
    assert proc._model_monitoring_endpoints == {}
    # input model registration removed as well
    assert proc._task.input_models == {}


def test_sync_monitored_models_unchanged_returns_false():
    proc = _make_processor(
        monitored={"mymodel": _monitoring()},
        versions={"mymodel": {1: "model-a"}},
        monitored_endpoints={"mymodel/1": _endpoint("mymodel/1", "model-a", "1")},
    )
    assert proc._sync_monitored_models() is False
    assert proc._task.configurations == {}  # nothing persisted
    assert proc._model_monitoring_update_request is False  # flag still consumed


# ---------------------------------------------------------------------------
# _sync_metric_logging
# ---------------------------------------------------------------------------

def test_sync_metric_logging_fixed_and_prefix_mapping():
    fixed = EndpointMetricLogging(endpoint="model/1")
    prefix = EndpointMetricLogging(endpoint="model/*")
    mon_prefix = EndpointMetricLogging(endpoint="mon/*")
    proc = _make_processor(endpoints=("model/1", "model/2", "other/1"))
    proc._model_monitoring_endpoints = {"mon/3": object()}
    proc._metric_logging = {"model/1": fixed, "model/*": prefix, "mon/*": mon_prefix}

    assert proc._sync_metric_logging() is True
    resolved = proc._endpoint_metric_logging
    # fixed entry wins over the prefix entry for the exact endpoint
    assert resolved["model/1"] is fixed
    assert resolved["model/2"] is prefix
    # monitored endpoints are matched as well
    assert resolved["mon/3"] is mon_prefix
    # non-matching endpoints get no metric logging
    assert "other/1" not in resolved


def test_sync_metric_logging_empty_config_is_noop():
    proc = _make_processor(endpoints=("model/1",))
    assert proc._sync_metric_logging() is False
    assert proc._endpoint_metric_logging == {}


# ---------------------------------------------------------------------------
# Auto-update end to end (live control plane)
# ---------------------------------------------------------------------------

def _register_model(tmp_path, project, name, content):
    t = Task.init(project_name=project, task_name="train_{}".format(content), output_uri=True)
    m = OutputModel(task=t, name=name, framework="custom")
    dest = t.get_output_destination() or t.get_logger().get_default_upload_destination()
    m.set_upload_destination(uri=dest)
    f = tmp_path / "model_{}.bin".format(content)
    f.write_bytes(content.encode())
    m.update_weights(weights_filename=str(f), auto_delete_file=False)
    t.flush(wait_for_uploads=True)
    return m.id


def test_monitored_models_auto_update_rolls_forward(live_server, tmp_path):
    proc = ModelRequestProcessor(force_create=True, name="mon-svc", project="Mon")
    proc.add_model_monitoring(
        ModelMonitoring(
            base_serving_url="lr",
            engine_type="sklearn",
            monitor_project="Mon",
            monitor_name="lr-model",
            max_versions=2,
        ),
        preprocess_code=None,
    )
    proc.serialize()

    # first model: served as version 1
    m1 = _register_model(tmp_path, "Mon", "lr-model", "v1")
    assert proc._update_monitored_models() is True
    assert proc._sync_monitored_models() is True
    assert set(proc._model_monitoring_endpoints) == {"lr/1"}
    assert proc._model_monitoring_endpoints["lr/1"].model_id == m1
    assert proc._model_monitoring_endpoints["lr/1"].engine_type == "sklearn"

    # second model: added as version 2, version 1 kept (max_versions=2)
    m2 = _register_model(tmp_path, "Mon", "lr-model", "v2")
    assert proc._update_monitored_models() is True
    assert proc._sync_monitored_models() is True
    assert set(proc._model_monitoring_endpoints) == {"lr/1", "lr/2"}
    assert proc._model_monitoring_endpoints["lr/2"].model_id == m2

    # third model: rolls forward - v1 (oldest) dropped, new model served as v3
    m3 = _register_model(tmp_path, "Mon", "lr-model", "v3")
    assert proc._update_monitored_models() is True
    assert proc._sync_monitored_models() is True
    assert set(proc._model_monitoring_endpoints) == {"lr/2", "lr/3"}
    assert proc._model_monitoring_endpoints["lr/3"].model_id == m3

    # steady state: nothing left to update
    assert proc._update_monitored_models() is False
