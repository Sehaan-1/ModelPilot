"""Tests for FastWriteCounter, the in-flight request counter behind the
"stall until no in-flight requests" gate in ModelRequestProcessor.deserialize().

The previous itertools.count() based implementation advanced both internal
counters on every value() read, and a concurrent inc()/dec() slipping in
between the two next() calls made reads transiently wrong (the gate could
observe 0 while requests were still in flight). The lock-guarded counter
must always return a consistent snapshot.
"""
import threading

from modelpilot.serving.model_request_processor import FastWriteCounter


def test_counter_inc_dec_value_semantics():
    counter = FastWriteCounter()
    assert counter.value() == 0

    counter.inc()
    counter.inc()
    assert counter.value() == 2

    # repeated reads are stable and side-effect free
    for _ in range(1000):
        assert counter.value() == 2

    counter.dec()
    assert counter.value() == 1
    counter.dec()
    assert counter.value() == 0


def test_counter_concurrent_reads_are_consistent():
    counter = FastWriteCounter()
    workers = 8
    iterations = 2000
    stop = threading.Event()
    errors = []

    # hold a single request in-flight for the entire run: the counter must
    # never transiently read below 1 (the stall-gate invariant)
    counter.inc()

    def worker():
        for _ in range(iterations):
            counter.inc()
            counter.dec()

    def monitor():
        while not stop.is_set():
            v = counter.value()
            if not 1 <= v <= workers + 1:
                errors.append(v)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    mon = threading.Thread(target=monitor)
    mon.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    mon.join(timeout=5)

    assert not errors, "transiently inconsistent reads observed: {}".format(errors[:5])
    assert counter.value() == 1
    counter.dec()
    assert counter.value() == 0


def test_counter_balanced_under_contention():
    counter = FastWriteCounter()
    threads = [
        threading.Thread(target=lambda: [counter.inc() for _ in range(5000)])
        for _ in range(4)
    ] + [
        threading.Thread(target=lambda: [counter.dec() for _ in range(5000)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counter.value() == 0
