"""Tests for canary endpoint validation and route building.

Previously, CanaryEP.weights had no validator and a weights/endpoints count
mismatch was only caught later in _update_canary_lookup, which printed a
warning and skipped the canary - leaving /serve/<canary> returning 404 with
no hard error. Validation now fails fast in CanaryEP / add_canary_endpoint,
and route building skips canaries that resolve to zero endpoints instead of
crashing _process_canary with a numpy error at request time.
"""
import pytest

from modelpilot.serving.endpoints import CanaryEP
from modelpilot.serving.model_request_processor import (
    EndpointModelLoadException,
    ModelRequestProcessor,
)


def _make_processor(endpoints=(), canaries=()):
    # bypass __init__ (requires a control plane Task); only the state maps are needed
    proc = ModelRequestProcessor.__new__(ModelRequestProcessor)
    proc._endpoints = {url: object() for url in endpoints}
    proc._model_monitoring_endpoints = {}
    proc._canary_endpoints = {c.endpoint: c for c in canaries}
    proc._canary_route = {}

    class _FakeLogger:
        def report_text(self, *args, **kwargs):
            pass

    class _FakeTask:
        id = "test-task"

        def get_logger(self):
            return _FakeLogger()

    proc._task = _FakeTask()
    proc._instance_task = None
    return proc


# --- CanaryEP.weights validators ---

def test_canary_weights_must_be_numeric():
    with pytest.raises(ValueError, match="must be a list of numbers"):
        CanaryEP(endpoint="c1", weights=["a", "b"], load_endpoints=["m/1", "m/2"])


def test_canary_weights_must_be_positive():
    for bad in ([0.0, 0.5], [0.5, -0.5]):
        with pytest.raises(ValueError, match="must be positive"):
            CanaryEP(endpoint="c1", weights=bad, load_endpoints=["m/1", "m/2"])


def test_canary_weights_must_not_be_empty():
    with pytest.raises(ValueError, match="at least one weight"):
        CanaryEP(endpoint="c1", weights=[], load_endpoint_prefix="m")
    with pytest.raises(ValueError, match="at least one weight"):
        CanaryEP(endpoint="c1", weights=None, load_endpoint_prefix="m")


def test_canary_weights_are_coerced_to_float():
    canary = CanaryEP(endpoint="c1", weights=["0.5", 1], load_endpoints=["m/1", "m/2"])
    assert canary.weights == [0.5, 1.0]


# --- add_canary_endpoint fails fast ---

def test_add_canary_rejects_weights_count_mismatch():
    proc = _make_processor()
    with pytest.raises(EndpointModelLoadException, match="weights count 1 does not match"):
        proc.add_canary_endpoint(CanaryEP(endpoint="c1", weights=[1.0], load_endpoints=["m/1", "m/2"]))
    assert proc._canary_endpoints == {}


def test_add_canary_rejects_neither_endpoints_nor_prefix():
    proc = _make_processor()
    with pytest.raises(EndpointModelLoadException, match="either a fixed set of endpoints"):
        proc.add_canary_endpoint(CanaryEP(endpoint="c1", weights=[1.0]))
    assert proc._canary_endpoints == {}


def test_add_canary_rejects_both_endpoints_and_prefix():
    proc = _make_processor()
    with pytest.raises(EndpointModelLoadException, match="with both"):
        proc.add_canary_endpoint(
            CanaryEP(endpoint="c1", weights=[1.0], load_endpoints=["m/1"], load_endpoint_prefix="m"))
    assert proc._canary_endpoints == {}


def test_add_canary_accepts_valid_forms():
    proc = _make_processor()
    proc.add_canary_endpoint(CanaryEP(endpoint="c1", weights=[0.5, 0.5], load_endpoints=["m/1", "m/2"]))
    proc.add_canary_endpoint(CanaryEP(endpoint="c2", weights=[1.0], load_endpoint_prefix="m"))
    assert set(proc._canary_endpoints) == {"c1", "c2"}


# --- _update_canary_lookup route building ---

def test_update_canary_lookup_builds_normalized_route():
    proc = _make_processor(endpoints=("m/1", "m/2"))
    proc._canary_endpoints = {"c1": CanaryEP(endpoint="c1", weights=[1.0, 3.0], load_endpoints=["m/1", "m/2"])}
    proc._update_canary_lookup()
    assert proc._canary_route["c1"] == {"endpoints": ["m/1", "m/2"], "weights": [0.25, 0.75]}


def test_update_canary_lookup_skips_unresolvable_fixed_canary(capsys):
    proc = _make_processor()  # no endpoints exist
    proc._canary_endpoints = {"c1": CanaryEP(endpoint="c1", weights=[1.0], load_endpoints=["m/1"])}
    proc._update_canary_lookup()
    assert proc._canary_route == {}
    assert "no resolvable endpoints" in capsys.readouterr().out


def test_update_canary_lookup_skips_prefix_canary_with_no_matches(capsys):
    proc = _make_processor(endpoints=("other/1",))
    proc._canary_endpoints = {"c1": CanaryEP(endpoint="c1", weights=[1.0, 1.0], load_endpoint_prefix="mymodel")}
    proc._update_canary_lookup()
    assert proc._canary_route == {}
    assert "matched no endpoints" in capsys.readouterr().out


def test_update_canary_lookup_prefix_route_latest_versions_first():
    proc = _make_processor(endpoints=("mymodel/1", "mymodel/2", "unrelated/1"))
    proc._canary_endpoints = {"c1": CanaryEP(endpoint="c1", weights=[2.0, 1.0], load_endpoint_prefix="mymodel")}
    proc._update_canary_lookup()
    # prefix mode: endpoints sorted so the highest version comes first, weights truncated to match
    route = proc._canary_route["c1"]
    assert route["endpoints"] == ["mymodel/2", "mymodel/1"]
    assert route["weights"] == pytest.approx([2.0 / 3.0, 1.0 / 3.0])
    # sampling must not raise and must resolve to a real endpoint
    assert proc._process_canary("c1") in route["endpoints"]
