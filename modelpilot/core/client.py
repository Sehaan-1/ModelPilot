import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from modelpilot.core.config import get_config
from modelpilot.core.utils import get_http_session_with_retry, sha256sum, zip_directory


class BackendClientError(RuntimeError):
    pass


def _prepare_upload_payload(local_path: Union[str, Path]) -> Tuple[Path, str, bool, Optional[tempfile.TemporaryDirectory]]:
    src = Path(local_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Path does not exist: {local_path}")
    if src.is_dir():
        tmp = tempfile.TemporaryDirectory(prefix="modelpilot_pkg_")
        zip_path = Path(tmp.name) / f"{src.name}.zip"
        zip_directory(src, zip_path)
        return zip_path, zip_path.name, True, tmp
    return src, src.name, False, None


class LocalBackendClient:
    def __init__(self, data_dir: Union[str, Path]):
        from modelpilot.backend.store import ModelPilotStore

        self.data_dir = Path(data_dir).expanduser().resolve()
        self.store = ModelPilotStore(self.data_dir)

    def get_or_create_project(self, project_name: str) -> str:
        return self.store.get_or_create_project(project_name)

    def get_project_name(self, project_id: str) -> str:
        return self.store.get_project_name(project_id)

    def create_task(self, **kwargs) -> Dict[str, Any]:
        return self.store.create_task(**kwargs)

    def init_task(self, **kwargs) -> Dict[str, Any]:
        return self.store.init_task(**kwargs)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_task(task_id)

    def query_tasks(self, **kwargs) -> Union[List[str], List[Dict[str, Any]]]:
        return self.store.query_tasks(**kwargs)

    def update_task(self, task_id: str, **kwargs) -> Dict[str, Any]:
        return self.store.update_task(task_id, **kwargs)

    def ping_task(self, task_id: str) -> None:
        self.store.ping_task(task_id)

    def upload_artifact(self, task_id: str, name: str, local_path: Union[str, Path]) -> Dict[str, Any]:
        upload_path, filename, is_archive, tmp = _prepare_upload_payload(local_path)
        try:
            return self.store.save_artifact_bytes(
                task_id=task_id,
                artifact_name=name,
                filename=filename,
                content_bytes=upload_path.read_bytes(),
                is_archive=is_archive,
            )
        finally:
            if tmp is not None:
                tmp.cleanup()

    def add_task_event(self, task_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        self.store.add_task_event(task_id, event_type, payload)

    def create_model(self, **kwargs) -> Dict[str, Any]:
        return self.store.create_model(**kwargs)

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_model(model_id)

    def query_models(self, **kwargs) -> List[Dict[str, Any]]:
        return self.store.query_models(**kwargs)

    def update_model(self, model_id: str, **kwargs) -> Dict[str, Any]:
        return self.store.update_model(model_id, **kwargs)

    def upload_model_weights(self, model_id: str, local_path: Union[str, Path]) -> Dict[str, Any]:
        upload_path, filename, _, tmp = _prepare_upload_payload(local_path)
        try:
            return self.store.save_model_bytes(
                model_id=model_id,
                filename=filename,
                content_bytes=upload_path.read_bytes(),
            )
        finally:
            if tmp is not None:
                tmp.cleanup()

    def publish_model(self, model_id: str) -> Dict[str, Any]:
        return self.store.update_model(model_id, ready=True)

    def resolve_local_file(self, uri: str) -> Optional[Path]:
        if uri.startswith("modelpilot://files/"):
            key = uri[len("modelpilot://files/"):]
            path = self.store.resolve_file_path(key)
            return path if path.exists() else None
        return None

    def upsert_telemetry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.store.upsert_telemetry(payload)

    def get_telemetry(self, container_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.store.get_telemetry(container_id=container_id)


class HttpBackendClient:
    def __init__(
        self,
        api_host: str,
        files_host: Optional[str] = None,
        access_key: str = "",
        secret_key: str = "",
        timeout: float = 60.0,
    ):
        self.api_host = api_host.rstrip("/")
        self.files_host = (files_host or api_host).rstrip("/")
        self.access_key = access_key
        self.secret_key = secret_key
        self.timeout = timeout
        self._session = get_http_session_with_retry()

    def _headers(self) -> Dict[str, str]:
        headers = {}
        if self.access_key:
            headers["X-ModelPilot-Access-Key"] = self.access_key
        if self.secret_key:
            headers["X-ModelPilot-Secret-Key"] = self.secret_key
        return headers

    def _request(self, method: str, path: str, **kwargs) -> Any:
        url = f"{self.api_host}{path}"
        headers = self._headers()
        if "headers" in kwargs and kwargs["headers"]:
            headers.update(kwargs.pop("headers"))
        kwargs.setdefault("timeout", self.timeout)
        resp = self._session.request(method, url, headers=headers, **kwargs)
        if resp.status_code == 404:
            return None
        if not resp.ok:
            raise BackendClientError(f"ModelPilot server error [{resp.status_code}] on {method} {path}: {resp.text}")
        if not resp.content:
            return {}
        return resp.json()

    def get_or_create_project(self, project_name: str) -> str:
        res = self._request("POST", "/api/v1/projects", json={"name": project_name})
        return res["id"]

    def get_project_name(self, project_id: str) -> str:
        res = self._request("GET", f"/api/v1/projects/{project_id}")
        return res["name"] if res else project_id

    def create_task(self, **kwargs) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/tasks", json=kwargs)

    def init_task(self, **kwargs) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/tasks/init", json=kwargs)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self._request("GET", f"/api/v1/tasks/{task_id}")

    def query_tasks(
        self,
        task_name: Optional[str] = None,
        project_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        task_filter: Optional[Dict[str, Any]] = None,
        additional_return_fields: Optional[List[str]] = None,
    ) -> Union[List[str], List[Dict[str, Any]]]:
        params: Dict[str, Any] = {}
        if task_name:
            params["task_name"] = task_name
        if project_name:
            params["project_name"] = project_name
        if tags:
            params["tags"] = tags
        if task_filter:
            if task_filter.get("type"):
                params["task_types"] = task_filter["type"]
            if task_filter.get("status"):
                params["statuses"] = task_filter["status"]
            if task_filter.get("system_tags"):
                params["system_tags"] = task_filter["system_tags"]
        if additional_return_fields:
            params["fields"] = additional_return_fields
        res = self._request("GET", "/api/v1/tasks", params=params)
        return (res or {}).get("tasks", [])

    def update_task(self, task_id: str, **kwargs) -> Dict[str, Any]:
        res = self._request("PATCH", f"/api/v1/tasks/{task_id}", json=kwargs)
        if res is None:
            raise BackendClientError(f"Task ID '{task_id}' not found")
        return res

    def ping_task(self, task_id: str) -> None:
        self._request("POST", f"/api/v1/tasks/{task_id}/ping")

    def upload_artifact(self, task_id: str, name: str, local_path: Union[str, Path]) -> Dict[str, Any]:
        upload_path, filename, is_archive, tmp = _prepare_upload_payload(local_path)
        try:
            with upload_path.open("rb") as fh:
                res = self._request(
                    "POST",
                    f"/api/v1/tasks/{task_id}/artifacts/{name}",
                    files={"file": (filename, fh)},
                    data={"is_archive": "true" if is_archive else "false"},
                )
            if res is None:
                raise BackendClientError(f"Task ID '{task_id}' not found")
            return res
        finally:
            if tmp is not None:
                tmp.cleanup()

    def add_task_event(self, task_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        self._request("POST", f"/api/v1/tasks/{task_id}/events", json={"event_type": event_type, "payload": payload})

    def create_model(self, **kwargs) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/models", json=kwargs)

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self._request("GET", f"/api/v1/models/{model_id}")

    def query_models(
        self,
        project_name: Optional[str] = None,
        model_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        only_published: bool = False,
        max_results: Optional[int] = None,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {
            "only_published": str(bool(only_published)).lower(),
            "include_archived": str(bool(include_archived)).lower(),
        }
        if project_name:
            params["project_name"] = project_name
        if model_name:
            params["model_name"] = model_name
        if tags:
            params["tags"] = tags
        if max_results is not None:
            params["max_results"] = int(max_results)
        res = self._request("GET", "/api/v1/models", params=params)
        return (res or {}).get("models", [])

    def update_model(self, model_id: str, **kwargs) -> Dict[str, Any]:
        res = self._request("PATCH", f"/api/v1/models/{model_id}", json=kwargs)
        if res is None:
            raise BackendClientError(f"Model ID '{model_id}' not found")
        return res

    def upload_model_weights(self, model_id: str, local_path: Union[str, Path]) -> Dict[str, Any]:
        upload_path, filename, _, tmp = _prepare_upload_payload(local_path)
        try:
            with upload_path.open("rb") as fh:
                res = self._request(
                    "POST",
                    f"/api/v1/models/{model_id}/upload",
                    files={"file": (filename, fh)},
                )
            if res is None:
                raise BackendClientError(f"Model ID '{model_id}' not found")
            return res
        finally:
            if tmp is not None:
                tmp.cleanup()

    def publish_model(self, model_id: str) -> Dict[str, Any]:
        res = self._request("POST", f"/api/v1/models/{model_id}/publish")
        if res is None:
            raise BackendClientError(f"Model ID '{model_id}' not found")
        return res

    def download_file_to(self, uri: str, dest_path: Path) -> Path:
        if uri.startswith("modelpilot://files/"):
            key = uri[len("modelpilot://files/"):]
            url = f"{self.files_host}/api/v1/files/{key}"
        else:
            url = uri
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        resp = self._session.get(url, headers=self._headers(), stream=True, timeout=self.timeout)
        if not resp.ok:
            raise BackendClientError(f"Failed downloading '{url}' [{resp.status_code}]: {resp.text}")
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
        tmp_path.replace(dest_path)
        return dest_path

    def upsert_telemetry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/telemetry/endpoints", json=payload) or {}

    def get_telemetry(self, container_id: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"container_id": container_id} if container_id else {}
        res = self._request("GET", "/api/v1/telemetry/endpoints", params=params)
        return (res or {}).get("endpoints", [])


_local_clients: Dict[Path, LocalBackendClient] = {}
_http_clients: Dict[Tuple[str, str, str, str], HttpBackendClient] = {}


def reset_backend_clients() -> None:
    _local_clients.clear()
    _http_clients.clear()


def get_backend_client() -> Union[LocalBackendClient, HttpBackendClient]:
    cfg = get_config()
    if cfg.is_remote:
        files_host = cfg.files_host or cfg.api_host
        key = (cfg.api_host, files_host, cfg.access_key, cfg.secret_key)
        client = _http_clients.get(key)
        if client is None:
            client = HttpBackendClient(
                api_host=cfg.api_host,
                files_host=files_host,
                access_key=cfg.access_key,
                secret_key=cfg.secret_key,
            )
            _http_clients[key] = client
        return client
    resolved_dir = cfg.data_dir.expanduser().resolve()
    client = _local_clients.get(resolved_dir)
    if client is None:
        client = LocalBackendClient(resolved_dir)
        _local_clients[resolved_dir] = client
    return client
