"""Tests for the statistics controller (modelpilot/statistics/metrics.py).

Covers the custom Prometheus metric types (ScalarHistogram / EnumHistogram),
their emitted samples, StatisticsController._report_value dispatch, logger
creation from EndpointMetricLogging configuration, and the
EndpointMetricLogging metrics converter.

Note on semantics: ScalarHistogram/EnumHistogram count *requests* (the `_sum`
sample is the number of observed requests, repeated per bucket), and each
observed value increments only the first matching bucket (per-bin, not
cumulative).
"""
import pytest
from prometheus_client import CollectorRegistry, Counter, Enum, Gauge, generate_latest

from modelpilot.serving.endpoints import EndpointMetricLogging
from modelpilot.statistics.metrics import EnumHistogram, ScalarHistogram, StatisticsController


# ---------------------------------------------------------------------------
# ScalarHistogram
# ---------------------------------------------------------------------------

def test_scalar_histogram_single_and_batch_observe():
    reg = CollectorRegistry()
    h = ScalarHistogram(name="scalar_basic", documentation="t", buckets=[0.5, 1.0], registry=reg)
    h.observe(0.3)  # first matching bound: 0.5
    h.observe([0.7, 0.2])  # batch: one per value

    buckets = [b.get() for b in h._buckets]
    assert buckets[:2] == [2.0, 1.0]  # per-bin counts: le=0.5 got 0.3+0.2, le=1.0 got 0.7
    assert h._sum.get() == 3.0  # number of observed values


def test_scalar_histogram_prometheus_samples():
    reg = CollectorRegistry()
    h = ScalarHistogram(name="scalar_samples", documentation="t", buckets=[0.5, 1.0], registry=reg)
    h.observe(0.3)
    h.observe([0.7, 5.0])  # 5.0 lands in the implicit +Inf bucket

    text = generate_latest(reg).decode()
    assert "# TYPE scalar_samples histogram" in text
    # per-bin bucket counts (+Inf bound is appended automatically)
    assert 'scalar_samples_bucket{le="0.5"} 1.0' in text
    assert 'scalar_samples_bucket{le="1.0"} 1.0' in text
    assert 'scalar_samples_bucket{le="+Inf"} 1.0' in text
    # request count is reported as _sum for every bucket
    assert 'scalar_samples_sum{le="0.5"} 3.0' in text
    assert 'scalar_samples_sum{le="+Inf"} 3.0' in text


def test_scalar_histogram_exemplar_recorded():
    reg = CollectorRegistry()
    h = ScalarHistogram(name="scalar_exemplar", documentation="t", buckets=[1.0], registry=reg)
    h.observe(0.5, exemplar={"trace_id": "abc123"})
    samples = [s for s in h._child_samples() if s.name == "_bucket"]
    assert samples[0].exemplar is not None
    assert samples[0].exemplar.labels == {"trace_id": "abc123"}


def test_scalar_histogram_invalid_exemplar_raises():
    reg = CollectorRegistry()
    h = ScalarHistogram(name="scalar_bad_exemplar", documentation="t", buckets=[1.0], registry=reg)
    with pytest.raises(ValueError):
        h.observe(0.5, exemplar={"invalid label name!": "x"})


# ---------------------------------------------------------------------------
# EnumHistogram
# ---------------------------------------------------------------------------

def test_enum_histogram_observe_and_samples():
    reg = CollectorRegistry()
    e = EnumHistogram(name="enum_basic", documentation="t", buckets=["cat", "dog"], registry=reg)
    e.observe("cat")
    e.observe(["dog", "cat"])

    text = generate_latest(reg).decode()
    assert 'enum_basic_bucket{enum="cat"} 2.0' in text
    assert 'enum_basic_bucket{enum="dog"} 1.0' in text
    # total number of observed values reported as _sum per bucket
    assert 'enum_basic_sum{enum="cat"} 3.0' in text


def test_enum_histogram_buckets_validation():
    reg = CollectorRegistry()
    with pytest.raises(ValueError, match="sorted order"):
        EnumHistogram(name="enum_unsorted", documentation="t", buckets=["b", "a"], registry=reg)
    with pytest.raises(ValueError, match="at least two"):
        EnumHistogram(name="enum_single", documentation="t", buckets=["only"], registry=reg)


def test_enum_histogram_buckets_coerced_to_str():
    reg = CollectorRegistry()
    e = EnumHistogram(name="enum_int", documentation="t", buckets=[1, 2], registry=reg)
    assert e._upper_bounds == ["1", "2"]
    e.observe("1")
    assert e._buckets["1"].get() == 1.0


def test_enum_histogram_unknown_value_raises():
    reg = CollectorRegistry()
    e = EnumHistogram(name="enum_unknown", documentation="t", buckets=["cat", "dog"], registry=reg)
    with pytest.raises(KeyError):
        e.observe("sheep")


# ---------------------------------------------------------------------------
# StatisticsController._report_value dispatch
# ---------------------------------------------------------------------------

def _make_controller():
    # no control plane needed: __init__ only stores the task
    return StatisticsController(task=None, kafka_server_url="localhost:9092", serving_id=None)


def test_report_value_dispatch():
    reg = CollectorRegistry()
    controller = _make_controller()
    hist = ScalarHistogram(name="dispatch_hist", documentation="t", buckets=[1.0], registry=reg)
    gauge = Gauge("dispatch_gauge", "t", registry=reg)
    counter = Counter("dispatch_counter", "t", registry=reg)
    enum = Enum("dispatch_enum", "t", states=["on", "off"], registry=reg)

    assert controller._report_value(hist, 0.5) is True
    assert hist._sum.get() == 1.0
    assert controller._report_value(gauge, 7) is True
    assert gauge._value.get() == 7.0
    assert controller._report_value(counter, 2) is True
    assert counter._value.get() == 2.0
    assert controller._report_value(enum, "on") is True
    text = generate_latest(reg).decode()
    assert 'dispatch_enum{dispatch_enum="on"} 1.0' in text
    assert 'dispatch_enum{dispatch_enum="off"} 0.0' in text


def test_report_value_no_logger_or_unknown_type():
    controller = _make_controller()
    assert controller._report_value(None, 1) is False
    assert controller._report_value(object(), 1) is False


# ---------------------------------------------------------------------------
# StatisticsController._create_prometheus_logger_class
# ---------------------------------------------------------------------------

def test_create_reserved_loggers():
    controller = _make_controller()
    latency = controller._create_prometheus_logger_class("reserved/model/1", "_latency", None)
    assert isinstance(latency, ScalarHistogram)
    # built-in latency buckets are used even without any endpoint configuration
    assert list(latency._upper_bounds)[:3] == [0.005, 0.01, 0.025]
    count = controller._create_prometheus_logger_class("reserved/model/1", "_count", None)
    assert isinstance(count, Counter)


def test_create_logger_from_endpoint_config():
    controller = _make_controller()
    config = EndpointMetricLogging(
        endpoint="cfg/model/1",
        metrics={
            "x1": {"type": "scalar", "buckets": [0.0, 1.0, 2.0]},
            "y": {"type": "enum", "buckets": ["cat", "dog"]},
            "latency": {"type": "value", "buckets": None},
            "hits": {"type": "counter", "buckets": None},
        },
    )
    scalar = controller._create_prometheus_logger_class("cfg/model/1", "x1", config)
    assert isinstance(scalar, ScalarHistogram)
    assert list(scalar._upper_bounds)[:3] == [0.0, 1.0, 2.0]
    assert isinstance(controller._create_prometheus_logger_class("cfg/model/1", "y", config), EnumHistogram)
    assert isinstance(controller._create_prometheus_logger_class("cfg/model/1", "latency", config), Gauge)
    assert isinstance(controller._create_prometheus_logger_class("cfg/model/1", "hits", config), Counter)


def test_create_logger_unknown_variable_or_missing_config():
    controller = _make_controller()
    config = EndpointMetricLogging(endpoint="unk/model/1", metrics={"x1": {"type": "scalar", "buckets": [0, 1]}})
    # variable not present in the endpoint configuration
    assert controller._create_prometheus_logger_class("unk/model/1", "other", config) is None
    # non-reserved variable without any endpoint configuration
    assert controller._create_prometheus_logger_class("unk/model/1", "x1", None) is None


def test_create_logger_sanitizes_metric_name():
    controller = _make_controller()
    metric = controller._create_prometheus_logger_class("my-model/1.5", "_count", None)
    # prometheus metric names may only contain [a-zA-Z0-9_:]
    assert metric._name == "my_model_1_5:_count"


# ---------------------------------------------------------------------------
# EndpointMetricLogging converter
# ---------------------------------------------------------------------------

def test_metric_logging_converter_dicts_to_metric_type():
    log = EndpointMetricLogging(
        endpoint="model/1",
        metrics={"x1": {"type": "scalar", "buckets": [0, 1]}, "y": {"type": "enum", "buckets": ["a", "b"]}},
    )
    assert isinstance(log.metrics["x1"], EndpointMetricLogging.MetricType)
    assert log.metrics["x1"].type == "scalar"
    assert log.metrics["y"].buckets == ["a", "b"]


def test_metric_logging_converter_keeps_metric_type_instances():
    mt = EndpointMetricLogging.MetricType(type="value")
    log = EndpointMetricLogging(endpoint="model/1", metrics={"latency": mt})
    assert log.metrics["latency"] is mt


def test_metric_logging_invalid_type_rejected():
    with pytest.raises(ValueError):
        EndpointMetricLogging(endpoint="model/1", metrics={"x1": {"type": "bogus", "buckets": []}})


def test_metric_logging_as_dict_roundtrip():
    log = EndpointMetricLogging(
        endpoint="model/*", metrics={"x1": {"type": "scalar", "buckets": [0, 1, 2]}})
    as_dict = log.as_dict(remove_null_entries=True)
    # plain nested dicts (e.g. after JSON storage), None entries removed
    assert as_dict == {"endpoint": "model/*", "metrics": {"x1": {"type": "scalar", "buckets": [0, 1, 2]}}}
    restored = EndpointMetricLogging(**as_dict)
    assert restored.as_dict() == log.as_dict()
