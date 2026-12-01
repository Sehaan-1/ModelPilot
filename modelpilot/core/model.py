from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Union

from modelpilot.core.client import get_backend_client
from modelpilot.core.storage import StorageManager
from modelpilot.core.utils import sha256sum

if TYPE_CHECKING:
    from modelpilot.core.task import Task


class Framework:
    tensorflow = "TensorFlow"
    tensorflowjs = "TensorFlow.js"
    keras = "Keras"
    pytorch = "PyTorch"
    caffe = "Caffe"
    caffe2 = "Caffe2"
    onnx = "ONNX"
    scikitlearn = "scikit-learn"
    xgboost = "XGBoost"
    lightgbm = "LightGBM"
    tensorrt = "TensorRT"
    catboost = "CatBoost"
    megatron = "Megatron"
    custom = "custom"

    @classmethod
    def normalize(cls, value: Optional[str]) -> str:
        if not value:
            return ""
        raw = str(value).strip()
        for k, v in cls.__dict__.items():
            if k.startswith("_") or callable(v):
                continue
            if raw.lower() in (k.lower(), str(v).lower()):
                return str(v)
        return raw


class Model:
    """ModelPilot Model Registry object."""

    def __init__(self, model_id: str, _data: Optional[Dict[str, Any]] = None):
        self._client = get_backend_client()
        data = _data if _data is not None else self._client.get_model(model_id)
        if not data:
            raise ValueError(f"Model ID '{model_id}' could not be found")
        self._data = data

    @property
    def id(self) -> str:
        return self._data["id"]

    @property
    def name(self) -> str:
        return self._data.get("name", "")

    @property
    def project(self) -> str:
        return self._data.get("project", "")

    @property
    def project_name(self) -> str:
        return self._data.get("project_name", "")

    @property
    def task(self) -> Optional[str]:
        return self._data.get("task_id")

    @property
    def framework(self) -> str:
        return self._data.get("framework", "")

    @property
    def url(self) -> str:
        return self._data.get("uri", "")

    @property
    def tags(self) -> List[str]:
        return list(self._data.get("tags") or [])

    @property
    def system_tags(self) -> List[str]:
        return list(self._data.get("system_tags") or [])

    @property
    def labels(self) -> Dict[str, Any]:
        return dict(self._data.get("labels") or {})

    @property
    def ready(self) -> bool:
        return bool(self._data.get("ready", False))

    @property
    def published(self) -> bool:
        return self.ready

    @property
    def _base_model(self) -> "Model":
        return self

    def reload(self) -> "Model":
        data = self._client.get_model(self.id)
        if not data:
            raise ValueError(f"Model ID '{self.id}' no longer exists")
        self._data = data
        return self

    def update(self, **kwargs) -> "Model":
        self._data = self._client.update_model(self.id, **kwargs)
        return self

    def publish(self) -> "Model":
        self._data = self._client.publish_model(self.id)
        return self

    def get_local_copy(self, extract_archive: bool = True, force_download: bool = False) -> Optional[str]:
        uri = self.url
        if not uri:
            return None
        return StorageManager.get_local_copy(
            remote_url=uri,
            extract_archive=extract_archive,
            force_download=force_download,
        )

    @classmethod
    def query_models(
        cls,
        project_name: Optional[str] = None,
        model_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        only_published: bool = False,
        max_results: Optional[int] = None,
        include_archived: bool = False,
    ) -> List["Model"]:
        client = get_backend_client()
        rows = client.query_models(
            project_name=project_name,
            model_name=model_name,
            tags=tags,
            only_published=only_published,
            max_results=max_results,
            include_archived=include_archived,
        )
        return [cls(model_id=row["id"], _data=row) for row in rows]


class InputModel(Model):
    """Read-only ModelPilot Model Registry reference used by inference services."""


class OutputModel(Model):
    """Writable ModelPilot Model Registry object used during training or manual upload."""

    def __init__(
        self,
        task: Optional["Task"] = None,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        framework: Optional[str] = None,
    ):
        from modelpilot.core.task import Task

        resolved_task = task or Task.current_task()
        self._client = get_backend_client()
        self._upload_destination: Optional[str] = None
        project_id = resolved_task.project if resolved_task else None
        project_name = resolved_task.get_project_name() if resolved_task else "Default"
        model_name = name or (resolved_task.name if resolved_task else "Model")
        data = self._client.create_model(
            name=model_name,
            project_id=project_id,
            project_name=project_name if not project_id else None,
            task_id=resolved_task.id if resolved_task else None,
            framework=Framework.normalize(framework),
            tags=list(tags or []),
        )
        super().__init__(model_id=data["id"], _data=data)
        self._task = resolved_task

    def set_upload_destination(self, uri: Optional[str]) -> None:
        self._upload_destination = uri or ""

    def update_labels(self, labels: Dict[str, Any]) -> None:
        self._data = self._client.update_model(self.id, labels=dict(labels or {}))

    def update_weights(
        self,
        weights_filename: Optional[Union[str, Path]] = None,
        register_uri: Optional[str] = None,
        auto_delete_file: bool = False,
        **kwargs,
    ) -> Optional[str]:
        if register_uri:
            self._data = self._client.update_model(self.id, uri=str(register_uri))
            return self.url

        if not weights_filename:
            return self.url

        src = Path(weights_filename).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Weights path '{weights_filename}' could not be found")

        dest = self._upload_destination or (
            self._task.get_output_destination() if self._task else ""
        )
        if dest and dest.startswith(("s3://", "gs://", "azure://", "file://")):
            if src.is_dir():
                import tempfile
                from modelpilot.core.utils import zip_directory

                with tempfile.TemporaryDirectory(prefix="modelpilot_mdl_") as tmp:
                    zip_path = Path(tmp) / f"{src.name}.zip"
                    zip_directory(src, zip_path)
                    uploaded_uri = StorageManager.upload_file(str(zip_path), dest)
                    file_hash, _ = sha256sum(zip_path)
            else:
                uploaded_uri = StorageManager.upload_file(str(src), dest)
                file_hash, _ = sha256sum(src)
            self._data = self._client.update_model(self.id, uri=uploaded_uri, file_hash=file_hash)
        else:
            self._data = self._client.upload_model_weights(self.id, src)

        if auto_delete_file and src.is_file():
            try:
                src.unlink()
            except OSError:
                pass
        return self.url
