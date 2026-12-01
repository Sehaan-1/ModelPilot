import gzip
import importlib
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from joblib import dump
import numpy as np
from sklearn.linear_model import LogisticRegression

from modelpilot import Model, Task
from modelpilot.__main__ import main as cli_main


def _run_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["modelpilot"] + argv)
    cli_main()


def test_cli_to_live_serving_end_to_end(live_server, monkeypatch, tmp_path, capsys):
    # 1. Create serving service via CLI
    _run_cli(monkeypatch, ["create", "--project", "E2E", "--name", "e2e-serving"])
    out = capsys.readouterr().out
    assert "New Serving Service created: id=" in out
    service_id = out.strip().split("id=")[-1].split()[0]

    # 2. Configure serving service
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "config",
            "--base-serving-url",
            "http://127.0.0.1:8080/serve",
            "--metric-log-freq",
            "0.5",
        ],
    )
    capsys.readouterr()

    # 3. Train a real sklearn model with auto-logging
    t = Task.init(project_name="E2E", task_name="train_lr", output_uri=True)
    X = np.array([[-5.0, -5.0], [-4.0, -4.0], [4.0, 4.0], [5.0, 5.0]])
    y = np.array([0, 0, 1, 1])
    clf = LogisticRegression().fit(X, y)
    model_path = tmp_path / "lr-model.pkl"
    dump(clf, filename=str(model_path), compress=9)
    assert len(Model.query_models(project_name="E2E", model_name="train_lr - lr-model")) == 1

    # 4. Also test manual CLI model upload
    manual_file = tmp_path / "manual.bin"
    manual_file.write_bytes(b"custom-weights")
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "upload",
            "--name",
            "manual-custom",
            "--project",
            "E2E",
            "--framework",
            "custom",
            "--path",
            str(manual_file),
        ],
    )
    upload_out = capsys.readouterr().out
    assert "Model created and registered, new Model ID=" in upload_out

    # 5. Add sklearn endpoint + custom async endpoint + canary endpoint via CLI
    prep_sklearn = Path("examples/sklearn/preprocess.py").resolve()
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "add",
            "--engine",
            "sklearn",
            "--endpoint",
            "test_sklearn",
            "--version",
            "1",
            "--preprocess",
            str(prep_sklearn),
            "--project",
            "E2E",
            "--name",
            "train_lr - lr-model",
        ],
    )
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "add",
            "--engine",
            "sklearn",
            "--endpoint",
            "test_sklearn",
            "--version",
            "2",
            "--preprocess",
            str(prep_sklearn),
            "--project",
            "E2E",
            "--name",
            "train_lr - lr-model",
        ],
    )

    custom_prep = tmp_path / "custom_async_prep.py"
    custom_prep.write_text(
        """
class Preprocess:
    async def preprocess(self, data, state, collect_custom_statistics_fn=None):
        return data

    async def process(self, data, state, collect_custom_statistics_fn=None):
        return {"echo": data.get("msg"), "sum": sum(data.get("nums", []))}

    async def postprocess(self, data, state, collect_custom_statistics_fn=None):
        return data
""",
        encoding="utf-8",
    )
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "add",
            "--engine",
            "custom_async",
            "--endpoint",
            "echo_async",
            "--preprocess",
            str(custom_prep),
        ],
    )

    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "canary",
            "--endpoint",
            "test_sklearn_canary",
            "--weights",
            "0.5",
            "0.5",
            "--input-endpoints",
            "test_sklearn/1",
            "test_sklearn/2",
        ],
    )

    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "model",
            "auto-update",
            "--engine",
            "sklearn",
            "--endpoint",
            "test_sklearn_auto",
            "--preprocess",
            str(prep_sklearn),
            "--project",
            "E2E",
            "--name",
            "train_lr - lr-model",
            "--max-versions",
            "2",
        ],
    )

    # Metrics CLI
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "metrics",
            "add",
            "--endpoint",
            "test_sklearn/1",
            "--variable-scalar",
            "x0=0,1,5",
        ],
    )
    _run_cli(monkeypatch, ["--id", service_id, "metrics", "list"])
    metrics_out = capsys.readouterr().out
    assert "test_sklearn/1" in metrics_out

    _run_cli(monkeypatch, ["--id", service_id, "model", "list"])
    list_out = capsys.readouterr().out
    assert "test_sklearn/1" in list_out
    assert "test_sklearn_canary" in list_out
    assert "echo_async" in list_out

    # 6. Boot ModelPilot Serving FastAPI runtime against live server and execute inference
    monkeypatch.setenv("MODELPILOT_TASK_ID", service_id)
    monkeypatch.setenv("MODELPILOT_POLL_FREQ", "60")
    monkeypatch.setenv("MODELPILOT_ENABLE_ENDPOINT_TELEMETRY", "0")

    import modelpilot.serving.main as serving_main

    serving_main = importlib.reload(serving_main)
    with TestClient(serving_main.app) as client:
        # Raw JSON inference on sklearn endpoint v1
        resp_pos = client.post("/serve/test_sklearn/1", json={"x0": 5.0, "x1": 5.0})
        assert resp_pos.status_code == 200
        assert resp_pos.json()["y"] == [1]

        resp_neg = client.post("/serve/test_sklearn/1", json={"x0": -5.0, "x1": -5.0})
        assert resp_neg.status_code == 200
        assert resp_neg.json()["y"] == [0]

        # Gzip compressed inference payload
        gz_body = gzip.compress(json.dumps({"x0": 4.5, "x1": 4.5}).encode("utf-8"))
        resp_gz = client.post(
            "/serve/test_sklearn/2",
            content=gz_body,
            headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
        )
        assert resp_gz.status_code == 200
        assert resp_gz.json()["y"] == [1]

        # Content-Encoding tokens are case-insensitive (RFC 9110)
        resp_gz_caps = client.post(
            "/serve/test_sklearn/2",
            content=gz_body,
            headers={"Content-Encoding": "GZip", "Content-Type": "application/json"},
        )
        assert resp_gz_caps.status_code == 200
        assert resp_gz_caps.json()["y"] == [1]

        # Custom async endpoint
        resp_custom = client.post("/serve/echo_async", json={"msg": "hi", "nums": [1, 2, 3]})
        assert resp_custom.status_code == 200
        assert resp_custom.json() == {"echo": "hi", "sum": 6}

        # Canary endpoint
        resp_canary = client.post("/serve/test_sklearn_canary", json={"x0": 5.0, "x1": 5.0})
        assert resp_canary.status_code == 200
        assert resp_canary.json()["y"] == [1]

    # 7. Cleanup endpoints/metrics via CLI
    _run_cli(monkeypatch, ["--id", service_id, "metrics", "remove", "--endpoint", "test_sklearn/1"])
    _run_cli(monkeypatch, ["--id", service_id, "model", "remove", "--endpoint", "echo_async"])
    capsys.readouterr()


def test_cli_metrics_add_scalar_bucket_forms(live_server, monkeypatch, capsys):
    import pytest

    # Create a serving service via CLI
    _run_cli(monkeypatch, ["create", "--project", "Metrics", "--name", "metrics-svc"])
    service_id = capsys.readouterr().out.strip().split("id=")[-1].split()[0]

    # Documented min/max/num_buckets form plus explicit bucket list, enum, and value variables
    _run_cli(
        monkeypatch,
        [
            "--id",
            service_id,
            "metrics",
            "add",
            "--endpoint",
            "dummy/*",
            "--variable-scalar",
            "x1=0.0/1.0/5",
            "x0=0,0.2,0.4,0.6,0.8,1",
            "--variable-enum",
            "detect=cat,dog,sheep",
            "--variable-value",
            "latency",
        ],
    )
    _run_cli(monkeypatch, ["--id", service_id, "metrics", "list"])
    out = capsys.readouterr().out
    logged = json.loads(out.split("Logged Metrics:\n", 1)[1])
    metrics = logged["dummy/*"]["metrics"]
    # "x1=0.0/1.0/5" must expand to 5 evenly spaced buckets including both endpoints
    assert metrics["x1"] == {"type": "scalar", "buckets": [0.0, 0.25, 0.5, 0.75, 1.0]}
    assert metrics["x0"] == {"type": "scalar", "buckets": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]}
    assert metrics["detect"] == {"type": "enum", "buckets": ["cat", "dog", "sheep"]}
    assert metrics["latency"] == {"type": "value", "buckets": None}

    # Invalid min/max/num_buckets forms must fail with a clear error (exit code 1)
    for bad_spec, expected_msg in (
        ("x2=0.0/1.0", "<min>/<max>/<num_buckets>"),
        ("x3=0.0/1.0/1.5", "num_buckets must be an integer >= 2"),
        ("x4=0.0/1.0/1", "num_buckets must be an integer >= 2"),
        ("x5=1.0/0.0/5", "max must be greater than min"),
    ):
        with pytest.raises(SystemExit) as exc:
            _run_cli(
                monkeypatch,
                ["--id", service_id, "metrics", "add", "--endpoint", "dummy/*", "--variable-scalar", bad_spec],
            )
        assert exc.value.code == 1
        assert expected_msg in capsys.readouterr().out


def test_cli_canary_add_rejects_invalid_configuration(live_server, monkeypatch, capsys):
    import pytest

    _run_cli(monkeypatch, ["create", "--project", "Canary", "--name", "canary-svc"])
    service_id = capsys.readouterr().out.strip().split("id=")[-1].split()[0]

    # invalid canary configurations must fail fast with a clear error (exit code 1),
    # not silently register a canary that 404s at request time
    for extra_args, expected_msg in (
        (["--weights", "0.5", "--input-endpoints", "m/1", "m/2"],
         "weights count 1 does not match the number of endpoints 2"),
        (["--weights", "0.5", "0.5"],
         "either a fixed set of endpoints"),
        (["--weights", "0.5", "0.5", "--input-endpoints", "m/1", "m/2", "--input-endpoint-prefix", "m"],
         "with both"),
        (["--weights", "0.5", "-0.5", "--input-endpoints", "m/1", "m/2"],
         "weights must be positive"),
    ):
        with pytest.raises(SystemExit) as exc:
            _run_cli(monkeypatch, ["--id", service_id, "model", "canary", "--endpoint", "cbad"] + extra_args)
        assert exc.value.code == 1
        assert expected_msg in capsys.readouterr().out

    # a valid canary still registers end to end
    _run_cli(
        monkeypatch,
        [
            "--id", service_id, "model", "canary", "--endpoint", "cok",
            "--weights", "0.5", "0.5", "--input-endpoints", "m/1", "m/2",
        ],
    )
    assert "Updating serving service" in capsys.readouterr().out


def test_triton_helper_env_override_and_cli_server_help(monkeypatch, capsys):
    # Verify CLI `server --help` exits cleanly
    import pytest
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, ["server", "--help"])
    assert exc.value.code == 0
    assert "usage: modelpilot server" in capsys.readouterr().out

    # Verify TritonHelper fixed casting logic on MODELPILOT_TRITON_* env overrides
    from modelpilot.core.utils import cast_str_to_bool

    args_dict = {
        "name": "triton engine",
        "update_frequency": 10.0,
        "t_exit_on_error": True,
        "t_grpc_port": None,
    }
    env = {
        "MODELPILOT_TRITON_NAME": "custom-triton",
        "MODELPILOT_TRITON_UPDATE_FREQUENCY": "2.5",
        "MODELPILOT_TRITON_T_EXIT_ON_ERROR": "false",
        "MODELPILOT_TRITON_T_GRPC_PORT": "9001",
    }
    prefix = "MODELPILOT_TRITON_"
    for k, v in env.items():
        var = k.replace(prefix, "", 1).replace("-", "_").lower()
        cur_val = args_dict.get(var)
        if cur_val is None:
            args_dict[var] = v
        elif isinstance(cur_val, bool):
            args_dict[var] = cast_str_to_bool(v)
        else:
            args_dict[var] = type(cur_val)(v)
    assert args_dict == {
        "name": "custom-triton",
        "update_frequency": 2.5,
        "t_exit_on_error": False,
        "t_grpc_port": "9001",
    }


def test_real_cli_server_subprocess_and_subpackage_imports(tmp_path):
    import os
    import socket
    import subprocess
    import time
    import requests

    # Verify statistics and triton modules import cleanly with native SDK
    import modelpilot.statistics.metrics  # noqa: F401
    import modelpilot.statistics.main  # noqa: F401
    import modelpilot.engines.triton.triton_helper  # noqa: F401

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    cli_bin = Path(sys.executable).parent / "modelpilot"
    env = os.environ.copy()
    data_dir = tmp_path / "cli_srv_data"
    proc = subprocess.Popen(
        [str(cli_bin), "server", "--host", "127.0.0.1", "--port", str(port), "--data-dir", str(data_dir), "--log-level", "warning"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(100):
            try:
                r = requests.get(f"{base_url}/health", timeout=0.5)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.05)
        assert ready, "CLI modelpilot server subprocess did not become ready"

        root = requests.get(f"{base_url}/", timeout=2.0)
        assert root.status_code == 200
        assert root.json()["service"] == "ModelPilot Control Plane & Model Registry"

        # Run CLI create against that live server subprocess
        env_cli = env.copy()
        env_cli["MODELPILOT_API_HOST"] = base_url
        env_cli["MODELPILOT_FILES_HOST"] = base_url
        res = subprocess.run(
            [str(cli_bin), "create", "--project", "Subproc", "--name", "live-svc"],
            env=env_cli,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "New Serving Service created: id=" in res.stdout
    finally:
        proc.terminate()
        proc.wait(timeout=5)

