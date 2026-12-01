import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from sklearn.linear_model import LogisticRegression

from modelpilot import Framework, InputModel, Logger, Model, OutputModel, StorageManager, Task
from modelpilot.backend.app import create_app
from modelpilot.core.storage import Artifacts
from modelpilot.core.telemetry import EndpointTelemetry
from modelpilot.core.utils import sha256sum


def test_server_auth_and_health(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELPILOT_SERVER_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MODELPILOT_API_ACCESS_KEY", "test-access")
    monkeypatch.setenv("MODELPILOT_API_SECRET_KEY", "test-secret")
    app = create_app(data_dir=tmp_path / "auth_srv")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/tasks").status_code == 401
    assert client.get("/api/v1/tasks", headers={"X-ModelPilot-Access-Key": "wrong"}).status_code == 401

    res = client.get(
        "/api/v1/tasks",
        headers={
            "X-ModelPilot-Access-Key": "test-access",
            "X-ModelPilot-Secret-Key": "test-secret",
        },
    )
    assert res.status_code == 200
    assert res.json()["tasks"] == []


def test_server_auth_negative_paths(monkeypatch, tmp_path):
    # auth env is read per request, so a single app instance covers all cases
    app = create_app(data_dir=tmp_path / "auth_neg")
    client = TestClient(app)
    tasks_url = "/api/v1/tasks"

    # REQUIRE_AUTH=1 but no credential pair configured: fail closed.
    # (previously empty-string credentials matched the empty expected values and got 200)
    monkeypatch.setenv("MODELPILOT_SERVER_REQUIRE_AUTH", "1")
    assert client.get(tasks_url).status_code == 401
    assert client.get(
        tasks_url, headers={"X-ModelPilot-Access-Key": "", "X-ModelPilot-Secret-Key": ""}
    ).status_code == 401
    # health endpoint stays open for probes
    assert client.get("/health").status_code == 200

    # with a configured pair: every partial or wrong combination is rejected
    monkeypatch.setenv("MODELPILOT_API_ACCESS_KEY", "ak")
    monkeypatch.setenv("MODELPILOT_API_SECRET_KEY", "sk")
    assert client.get(tasks_url).status_code == 401  # no headers
    assert client.get(tasks_url, headers={"X-ModelPilot-Access-Key": "ak"}).status_code == 401
    assert client.get(tasks_url, headers={"X-ModelPilot-Secret-Key": "sk"}).status_code == 401
    assert client.get(
        tasks_url, headers={"X-ModelPilot-Access-Key": "ak", "X-ModelPilot-Secret-Key": "wrong"}
    ).status_code == 401
    assert client.get(
        tasks_url, headers={"X-ModelPilot-Access-Key": "wrong", "X-ModelPilot-Secret-Key": "sk"}
    ).status_code == 401
    assert client.get(
        tasks_url, headers={"X-ModelPilot-Access-Key": "ak", "X-ModelPilot-Secret-Key": "sk"}
    ).status_code == 200

    # REQUIRE_AUTH not set but keys configured: auth is still enforced
    monkeypatch.setenv("MODELPILOT_SERVER_REQUIRE_AUTH", "0")
    assert client.get(tasks_url).status_code == 401
    assert client.get(
        tasks_url, headers={"X-ModelPilot-Access-Key": "ak", "X-ModelPilot-Secret-Key": "sk"}
    ).status_code == 200

    # fully disabled: open access
    monkeypatch.delenv("MODELPILOT_API_ACCESS_KEY")
    monkeypatch.delenv("MODELPILOT_API_SECRET_KEY")
    assert client.get(tasks_url).status_code == 200


def test_sdk_tasks_models_artifacts_and_telemetry_http(live_server, tmp_path):
    base_url, _ = live_server

    svc = Task.create(project_name="Serving", task_name="control-plane", task_type="service")
    assert svc.id
    assert svc.get_project_name() == "Serving"

    # Query tasks as IDs vs field dicts
    id_list = Task.query_tasks(project_name="Serving", task_name="^control-plane$")
    assert svc.id in id_list
    dict_list = Task.query_tasks(
        project_name="Serving",
        task_name="control",
        additional_return_fields=["id", "name", "project", "tags"],
    )
    assert any(item["id"] == svc.id and item["name"] == "control-plane" for item in dict_list)

    # Parameters, configs, artifacts, input models, ping
    svc.set_parameter("General/serving_base_url", "http://127.0.0.1:8080/serve")
    assert svc.get_parameters_as_dict()["General"]["serving_base_url"] == "http://127.0.0.1:8080/serve"
    svc.set_configuration_object("endpoints", {"a": {"engine_type": "sklearn"}})
    assert svc.get_configuration_object_as_dict("endpoints") == {"a": {"engine_type": "sklearn"}}

    preprocess_file = tmp_path / "prep.py"
    preprocess_file.write_text("class Preprocess:\n    pass\n", encoding="utf-8")
    meta = svc.upload_artifact("prep_code", preprocess_file)
    local_raw = svc.artifacts["prep_code"].get_local_copy(extract_archive=False)
    assert local_raw and Path(local_raw).exists()
    computed_hash, _ = sha256sum(local_raw, block_size=Artifacts._hash_block_size)
    assert computed_hash == meta["hash"] == svc.artifacts["prep_code"].hash

    # Directory artifact zips & extracts automatically
    pkg_dir = tmp_path / "pkg_preprocess"
    pkg_dir.mkdir()
    (pkg_dir / "preprocess.py").write_text("VALUE = 42\n", encoding="utf-8")
    svc.upload_artifact("pkg_code", pkg_dir)
    extracted = svc.artifacts["pkg_code"].get_local_copy(extract_archive=True)
    assert Path(extracted).is_dir()
    assert (Path(extracted) / "preprocess.py").read_text(encoding="utf-8") == "VALUE = 42\n"

    # Logger & telemetry
    logger = svc.get_logger()
    assert isinstance(logger, Logger)
    logger.report_text("service ready")
    logger.report_scalar("CPU", "util", 12.5, iteration=1)

    telemetry = EndpointTelemetry(
        endpoint_name="ep",
        model_name="m1",
        model="mid1",
        model_url=f"{base_url}/models/mid1",
        model_source="ModelPilot",
        endpoint_url="http://127.0.0.1:8080/serve/ep",
        preprocess_artifact="prep_code",
        container_id="ctr-1",
        flush_interval_sec=0.1,
    )
    telemetry.on_request()
    telemetry.on_response()
    telemetry.on_request()
    telemetry.on_response()
    deadline = time.time() + 5.0
    rows = []
    while time.time() < deadline:
        rows = svc._client.get_telemetry(container_id="ctr-1")
        if rows and rows[0]["requests_total"] >= 2:
            break
        time.sleep(0.05)
    telemetry.stop()
    assert rows and rows[0]["requests_total"] == 2
    assert rows[0]["requests_in_flight"] == 0
    assert rows[0]["model_source"] == "ModelPilot"

    # Model creation, upload, query, publish, input model delete
    train_task = Task.init(project_name="ML", task_name="trainer", output_uri=True)
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"MODEL-BYTES-123")
    om = OutputModel(task=train_task, name="clf-model", framework="scikitlearn")
    assert om.framework == Framework.scikitlearn
    om.update_labels({"neg": 0, "pos": 1})
    om.update_weights(weights)
    assert Model.query_models(project_name="ML", only_published=True) == []
    om.publish()
    published = Model.query_models(project_name="ML", model_name="^clf-model$", only_published=True)
    assert len(published) == 1
    assert published[0].labels == {"neg": 0, "pos": 1}

    inp = InputModel(model_id=om.id)
    assert Path(inp.get_local_copy()).read_bytes() == b"MODEL-BYTES-123"

    svc.set_input_model(model_id=om.id, name="serve/ep")
    svc.reload()
    assert svc._data["input_models"]["serve/ep"] == om.id
    svc.delete_input_models(["serve/ep"])
    svc.reload()
    assert "serve/ep" not in svc._data["input_models"]
    svc.ping()


def test_joblib_autolog_both_import_orders(live_server, tmp_path):
    # Pre-bound import order: `from joblib import dump` before Task.init
    from joblib import dump as pre_bound_dump, load

    t = Task.init(project_name="AutoLog", task_name="train sklearn", output_uri=True)
    assert t.id
    clf = LogisticRegression().fit(np.array([[0.0, 0.0], [10.0, 10.0]]), np.array([0, 1]))
    p1 = tmp_path / "model_pre.pkl"
    pre_bound_dump(clf, str(p1), compress=9)

    # Late import order
    import joblib
    p2 = tmp_path / "model_late.pkl"
    joblib.dump(clf, str(p2), compress=0)

    models = Model.query_models(project_name="AutoLog")
    names = {m.name for m in models}
    assert "train sklearn - model_pre" in names
    assert "train sklearn - model_late" in names
    for m in models:
        loaded = load(m.get_local_copy())
        assert int(loaded.predict([[10.0, 10.0]])[0]) == 1


def test_storage_manager_local_file_roundtrip(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello modelpilot", encoding="utf-8")
    dest_dir = tmp_path / "bucket"
    uri = StorageManager.upload_file(str(src), f"file://{dest_dir}/")
    assert uri.startswith("file://")
    fetched = StorageManager.get_local_copy(uri)
    assert Path(fetched).read_text(encoding="utf-8") == "hello modelpilot"
