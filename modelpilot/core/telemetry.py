import threading
from typing import Any, Dict, List, Optional

from modelpilot.core.client import get_backend_client


class EndpointTelemetry:
    """Tracks endpoint lifecycle and request/response counts without blocking inference requests."""

    def __init__(
        self,
        endpoint_name: str,
        model_name: str,
        model: str,
        model_url: str,
        model_source: str = "ModelPilot",
        model_version: Optional[str] = None,
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
        input_size: Any = None,
        input_type: Any = None,
        endpoint_url: str = "",
        preprocess_artifact: Optional[str] = None,
        container_id: str = "",
        force_register: bool = True,
        flush_interval_sec: float = 2.0,
    ):
        self._client = get_backend_client()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._flush_interval_sec = float(flush_interval_sec)
        self._pending_requests = 0
        self._pending_in_flight = 0
        self._payload: Dict[str, Any] = {
            "container_id": container_id or "default",
            "endpoint_name": endpoint_name,
            "model_name": model_name,
            "model": model,
            "model_url": model_url,
            "model_source": model_source,
            "model_version": model_version,
            "tags": list(tags or []),
            "system_tags": list(system_tags or []),
            "input_size": input_size,
            "input_type": input_type,
            "endpoint_url": endpoint_url,
            "preprocess_artifact": preprocess_artifact,
        }
        if force_register:
            self._send({"action": "register", **self._payload})

        self._worker = threading.Thread(target=self._flush_loop, daemon=True)
        self._worker.start()

    def _send(self, payload: Dict[str, Any]) -> None:
        try:
            self._client.upsert_telemetry(payload)
        except Exception:
            pass

    def _flush_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._flush_interval_sec):
            self.flush()

    def flush(self) -> None:
        with self._lock:
            req_delta = self._pending_requests
            in_flight_delta = self._pending_in_flight
            if req_delta == 0 and in_flight_delta == 0:
                return
            self._pending_requests = 0
            self._pending_in_flight = 0
            container_id = self._payload["container_id"]
            endpoint_url = self._payload["endpoint_url"]
            endpoint_name = self._payload["endpoint_name"]

        self._send(
            {
                "action": "heartbeat",
                "container_id": container_id,
                "endpoint_url": endpoint_url,
                "endpoint_name": endpoint_name,
                "requests_delta": req_delta,
                "in_flight_delta": in_flight_delta,
            }
        )

    def update(self, **kwargs) -> None:
        with self._lock:
            self._payload.update(kwargs)
            payload = {"action": "update", **self._payload}
        self._send(payload)

    def on_request(self) -> None:
        with self._lock:
            self._pending_requests += 1
            self._pending_in_flight += 1

    def on_response(self) -> None:
        with self._lock:
            self._pending_in_flight -= 1

    def stop(self) -> None:
        self._stop_event.set()
        self.flush()
        with self._lock:
            payload = {
                "action": "stop",
                "container_id": self._payload["container_id"],
                "endpoint_url": self._payload["endpoint_url"],
                "endpoint_name": self._payload["endpoint_name"],
            }
        self._send(payload)
