"""Tests for FastSimpleQueue, the queue feeding the Kafka statistics thread.

The previous implementation throttled the not-empty notification to once per
_default_wait_timeout (10s) window (and never fired it during the first 10s
after construction), so items put while the consumer was blocked in get()
could sit ~10s before being consumed. put() must now always notify.
"""
import threading
import time

from modelpilot.serving.model_request_processor import FastSimpleQueue

# generous bound: well below the old 10s stall, far above the expected ms-scale delivery
_DELIVERY_TIMEOUT = 5.0


def test_fifo_and_nonblocking_get():
    q = FastSimpleQueue()
    assert q.get(block=False) is None

    q.put(1, block=False)
    q.put(2, block=False)
    assert q.get(block=False) == 1
    assert q.get(block=False) == 2
    assert q.get(block=False) is None


def test_put_notifies_blocked_consumer_immediately():
    q = FastSimpleQueue()
    received = []
    consumer = threading.Thread(target=lambda: received.append(q.get(block=True)), daemon=True)
    consumer.start()
    # let the consumer block in get() before the put
    time.sleep(0.2)
    q.put({"_url": "ep/1"}, block=False)

    consumer.join(timeout=_DELIVERY_TIMEOUT)
    assert received == [{"_url": "ep/1"}]


def test_every_put_notifies_not_just_the_first():
    q = FastSimpleQueue()
    received = []

    def consume():
        received.append(q.get(block=True))
        received.append(q.get(block=True))

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    time.sleep(0.2)

    q.put("a", block=False)
    deadline = time.time() + _DELIVERY_TIMEOUT
    while not received and time.time() < deadline:
        time.sleep(0.01)
    assert received == ["a"], "first put was not delivered promptly"

    # the event was cleared when the consumer woke; a second put while the
    # consumer is blocked again must still notify (old code stalled ~10s here)
    q.put("b", block=False)
    consumer.join(timeout=_DELIVERY_TIMEOUT)
    assert received == ["a", "b"]


def test_many_producers_single_consumer():
    q = FastSimpleQueue()
    n_items = 200
    received = []
    done = threading.Event()

    def consume():
        for _ in range(n_items):
            received.append(q.get(block=True))
        done.set()

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    for i in range(n_items):
        q.put(i, block=False)

    assert done.wait(timeout=_DELIVERY_TIMEOUT * 2)
    consumer.join(timeout=1)
    assert sorted(received) == list(range(n_items))
