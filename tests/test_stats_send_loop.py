"""Tests for the resilience of the Kafka statistics background send loop.

The loop runs in a daemon thread and must survive transient queue and
producer failures - nothing restarts it, so a dead loop means silently
losing all metrics observability.
"""
import threading
import time

import kafka.errors
import pytest

from modelpilot.serving.model_request_processor import FastSimpleQueue, ModelRequestProcessor


class _FakeFuture:
    def __init__(self, exc=None):
        self._exc = exc

    def get(self):
        if self._exc:
            raise self._exc


class _FakeProducer:
    """KafkaProducer stand-in: records sent batches, can be scripted to fail."""

    def __init__(self):
        self.sent = []
        self.failures_before_success = 0

    def send(self, topic, value):
        if any(isinstance(v, dict) and v.get("_too_large") for v in value):
            return _FakeFuture(kafka.errors.MessageSizeTooLargeError("message too large"))
        if self.failures_before_success > 0:
            self.failures_before_success -= 1
            return _FakeFuture(RuntimeError("transient kafka failure"))
        self.sent.append(list(value))
        return _FakeFuture()


def _make_processor():
    # bypass __init__ (requires a control plane Task); the loop only needs these two
    proc = ModelRequestProcessor.__new__(ModelRequestProcessor)
    proc._kafka_stats_url = "localhost:9092"
    proc._stats_queue = FastSimpleQueue()
    return proc


def _wait_for(condition, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _start_loop(proc, monkeypatch, fake, factory=None):
    monkeypatch.setattr("kafka.KafkaProducer", factory or (lambda *a, **k: fake))
    # no backoff delay in tests
    monkeypatch.setattr(ModelRequestProcessor, "_stats_kafka_retry_delay_sec", 0)
    t = threading.Thread(target=proc._stats_send_loop, daemon=True)
    t.start()
    return t


def test_stats_send_loop_survives_queue_exceptions(monkeypatch):
    fake = _FakeProducer()
    proc = _make_processor()
    # pre-seed so the first successful get returns immediately (no 10s event wait)
    stats = {"_url": "ep/1", "_count": 1}
    proc._stats_queue.put(stats, block=False)

    real_get = proc._stats_queue.get
    calls = {"n": 0}

    def flaky_get(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient queue error")
        return real_get(*args, **kwargs)

    monkeypatch.setattr(proc._stats_queue, "get", flaky_get)
    t = _start_loop(proc, monkeypatch, fake)

    # the first drain attempt raised, yet the batch must still be delivered
    assert _wait_for(lambda: bool(fake.sent))
    assert fake.sent == [[stats]]
    assert t.is_alive()


def test_stats_send_loop_retries_failed_send_without_dropping(monkeypatch):
    fake = _FakeProducer()
    fake.failures_before_success = 2
    created = []

    def factory(*args, **kwargs):
        created.append(1)
        return fake

    proc = _make_processor()
    stats = {"_url": "ep/1", "_latency": 0.1}
    proc._stats_queue.put(stats, block=False)
    t = _start_loop(proc, monkeypatch, fake, factory=factory)

    # batch is preserved and eventually delivered; producer was recreated after the failures
    assert _wait_for(lambda: bool(fake.sent))
    assert fake.sent == [[stats]]
    assert len(created) >= 2
    assert t.is_alive()


def test_stats_send_loop_splits_oversize_batches(monkeypatch):
    fake = _FakeProducer()

    proc = _make_processor()
    # two normal entries, but one of them is too large for a single message
    s_big, s_ok = {"_url": "a", "_too_large": True}, {"_url": "b"}
    proc._stats_queue.put(s_big, block=False)
    proc._stats_queue.put(s_ok, block=False)
    t = _start_loop(proc, monkeypatch, fake)

    # the combined batch is rejected -> split in half -> the single oversize entry is dropped
    # (cannot be split further) with a warning, and the remaining entry is still delivered
    assert _wait_for(lambda: bool(fake.sent))
    assert fake.sent == [[s_ok]]
    assert t.is_alive()


def test_stats_send_loop_not_started_without_kafka_url(capsys):
    proc = _make_processor()
    proc._kafka_stats_url = None
    # returns immediately instead of starting the loop
    proc._stats_send_loop()
    assert "No Kafka Statistics service configured" in capsys.readouterr().out
