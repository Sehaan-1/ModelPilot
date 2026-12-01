import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from modelpilot.backend.app import create_app
from modelpilot.core.client import reset_backend_clients
from modelpilot.core.config import reset_config_cache
from modelpilot.core.task import Task


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(autouse=True)
def clean_modelpilot_state(monkeypatch, tmp_path):
    for var in (
        "MODELPILOT_API_HOST",
        "MODELPILOT_WEB_HOST",
        "MODELPILOT_FILES_HOST",
        "MODELPILOT_API_ACCESS_KEY",
        "MODELPILOT_API_SECRET_KEY",
        "MODELPILOT_DATA_DIR",
        "MODELPILOT_CACHE_DIR",
        "MODELPILOT_CONFIG_FILE",
        "MODELPILOT_TASK_ID",
        "MODELPILOT_INFERENCE_TASK_ID",
        "MODELPILOT_SERVER_REQUIRE_AUTH",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MODELPILOT_DATA_DIR", str(tmp_path / "mp_data"))
    monkeypatch.setenv("MODELPILOT_CACHE_DIR", str(tmp_path / "mp_cache"))
    monkeypatch.setenv("MODELPILOT_CONFIG_FILE", str(tmp_path / "nonexistent.conf"))
    Task._current_task = None
    reset_config_cache()
    reset_backend_clients()
    yield
    Task._current_task = None
    reset_config_cache()
    reset_backend_clients()


@pytest.fixture()
def live_server(monkeypatch, tmp_path):
    port = _free_port()
    server_dir = tmp_path / "server_data"
    app = create_app(data_dir=server_dir)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "Live ModelPilot test server failed to start"

    base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("MODELPILOT_API_HOST", base_url)
    monkeypatch.setenv("MODELPILOT_WEB_HOST", base_url)
    monkeypatch.setenv("MODELPILOT_FILES_HOST", base_url)
    reset_config_cache()
    reset_backend_clients()

    yield base_url, Path(server_dir)

    server.should_exit = True
    thread.join(timeout=5.0)
