import builtins
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from modelpilot.core.client import get_backend_client
from modelpilot.core.config import get_config
from modelpilot.core.logger import Logger
from modelpilot.core.storage import StorageManager


class TaskTypes:
    training = "training"
    testing = "testing"
    inference = "inference"
    service = "service"
    monitor = "monitor"
    controller = "controller"
    custom = "custom"


class Session:
    """Lightweight session handle for ModelPilot backend clients."""

    _clients: Dict[str, str] = {}

    def __init__(self, client: Any = None):
        self.client = client or get_backend_client()

    @classmethod
    def add_client(cls, package_name: str, version: str) -> None:
        cls._clients[str(package_name)] = str(version)


def get_or_create_project(session: Any = None, project_name: str = "Default") -> str:
    client = getattr(session, "client", None) or get_backend_client()
    return client.get_or_create_project(project_name)


class ArtifactProxy:
    """Represents an uploaded task artifact with local-copy download & verification."""

    def __init__(self, data: Dict[str, Any]):
        self._data = dict(data)

    @property
    def name(self) -> str:
        return self._data.get("name", "")

    @property
    def uri(self) -> str:
        return self._data.get("uri", "")

    @property
    def hash(self) -> str:
        return self._data.get("hash", "")

    @property
    def size(self) -> int:
        return int(self._data.get("size") or 0)

    @property
    def is_archive(self) -> bool:
        return bool(self._data.get("is_archive", False))

    def get_local_copy(self, extract_archive: bool = True, force_download: bool = False) -> Optional[str]:
        if not self.uri:
            return None
        return StorageManager.get_local_copy(
            remote_url=self.uri,
            extract_archive=extract_archive,
            force_download=force_download,
        )


_hook_lock = threading.RLock()
_import_hook_installed = False
_hook_tls = threading.local()


def _register_saved_model(filepath: Union[str, Path], framework: str) -> None:
    task = Task.current_task()
    if not task or not task._auto_output_enabled:
        return
    if getattr(_hook_tls, "active", False):
        return
    path = Path(filepath).expanduser().resolve()
    if not path.exists():
        return
    _hook_tls.active = True
    try:
        from modelpilot.core.model import OutputModel

        model_name = f"{task.name} - {path.stem}"
        om = OutputModel(task=task, name=model_name, framework=framework)
        if task._model_label_enum:
            om.update_labels(task._model_label_enum)
        om.update_weights(weights_filename=str(path), auto_delete_file=False)
    except Exception:
        pass
    finally:
        _hook_tls.active = False


def _patch_loaded_frameworks() -> None:
    if getattr(_hook_tls, "patching", False):
        return
    with _hook_lock:
        _hook_tls.patching = True
        try:
            if "joblib" in sys.modules:
                _patch_joblib()
            if "xgboost" in sys.modules:
                _patch_xgboost()
            if "lightgbm" in sys.modules:
                _patch_lightgbm()
            if "tensorflow" in sys.modules or "keras" in sys.modules:
                _patch_keras()
        finally:
            _hook_tls.patching = False


def _install_framework_hooks() -> None:
    global _import_hook_installed
    _patch_loaded_frameworks()
    with _hook_lock:
        if _import_hook_installed:
            return
        _import_hook_installed = True
        orig_import = builtins.__import__
        watched = {"joblib", "xgboost", "lightgbm", "keras", "tensorflow"}

        def wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
            mod = orig_import(name, globals, locals, fromlist, level)
            top = name.split(".", 1)[0]
            if top in watched:
                _patch_loaded_frameworks()
            return mod

        builtins.__import__ = wrapped_import


def _patch_joblib() -> None:
    try:
        import joblib
        from joblib import numpy_pickle

        if getattr(numpy_pickle, "_modelpilot_patched", False):
            return
        orig_dump = numpy_pickle.dump

        def wrapped_dump(value, filename, compress=0, protocol=None, *args, **kwargs):
            prev_depth = getattr(_hook_tls, "dump_depth", 0)
            _hook_tls.dump_depth = prev_depth + 1
            try:
                res = orig_dump(value, filename, compress=compress, protocol=protocol, *args, **kwargs)
            finally:
                _hook_tls.dump_depth = prev_depth
            if prev_depth == 0 and isinstance(filename, (str, Path)):
                _register_saved_model(filename, "scikit-learn")
            return res

        numpy_pickle.dump = wrapped_dump
        joblib.dump = wrapped_dump

        # Replace already-imported `from joblib import dump` bindings in loaded modules
        for mod in list(sys.modules.values()):
            mod_dict = getattr(mod, "__dict__", None)
            if not isinstance(mod_dict, dict):
                continue
            for attr, obj in list(mod_dict.items()):
                if obj is orig_dump:
                    try:
                        mod_dict[attr] = wrapped_dump
                    except Exception:
                        pass

        # Fallback for closures referencing orig_dump directly (compress != 0 and compress == 0)
        orig_write_fo = getattr(numpy_pickle, "_write_fileobject", None)
        if callable(orig_write_fo):
            class _HookedWriteCtx:
                def __init__(self, inner, fname):
                    self._inner = inner
                    self._fname = fname

                def __enter__(self):
                    return self._inner.__enter__()

                def __exit__(self, exc_type, exc_val, exc_tb):
                    ret = self._inner.__exit__(exc_type, exc_val, exc_tb)
                    if exc_type is None:
                        _register_saved_model(self._fname, "scikit-learn")
                    return ret

                def __getattr__(self, item):
                    return getattr(self._inner, item)

            def wrapped_write_fo(filename, *args, **kwargs):
                ctx = orig_write_fo(filename, *args, **kwargs)
                if getattr(_hook_tls, "dump_depth", 0) == 0 and isinstance(filename, (str, Path)):
                    return _HookedWriteCtx(ctx, filename)
                return ctx

            numpy_pickle._write_fileobject = wrapped_write_fo

        pickler_cls = getattr(numpy_pickle, "NumpyPickler", None)
        if pickler_cls is not None and hasattr(pickler_cls, "dump"):
            orig_pickler_dump = pickler_cls.dump

            def wrapped_pickler_dump(self, obj):
                res = orig_pickler_dump(self, obj)
                if getattr(_hook_tls, "dump_depth", 0) == 0:
                    fh = getattr(self, "file_handle", None)
                    fname = getattr(fh, "name", None)
                    if type(fh).__name__ == "BufferedWriter" and isinstance(fname, (str, Path)):
                        try:
                            fh.flush()
                        except Exception:
                            pass
                        _register_saved_model(fname, "scikit-learn")
                return res

            pickler_cls.dump = wrapped_pickler_dump

        numpy_pickle._modelpilot_patched = True
    except Exception:
        pass


def _patch_xgboost() -> None:
    try:
        import xgboost

        booster_cls = xgboost.Booster
        if getattr(booster_cls, "_modelpilot_patched", False):
            return
        orig_save = booster_cls.save_model

        def wrapped_save(self, fname, *args, **kwargs):
            res = orig_save(self, fname, *args, **kwargs)
            if isinstance(fname, (str, Path)):
                _register_saved_model(fname, "XGBoost")
            return res

        booster_cls.save_model = wrapped_save
        booster_cls._modelpilot_patched = True
    except Exception:
        pass


def _patch_lightgbm() -> None:
    try:
        import lightgbm

        booster_cls = lightgbm.Booster
        if getattr(booster_cls, "_modelpilot_patched", False):
            return
        orig_save = booster_cls.save_model

        def wrapped_save(self, filename, *args, **kwargs):
            res = orig_save(self, filename, *args, **kwargs)
            if isinstance(filename, (str, Path)):
                _register_saved_model(filename, "LightGBM")
            return res

        booster_cls.save_model = wrapped_save
        booster_cls._modelpilot_patched = True
    except Exception:
        pass


def _patch_keras() -> None:
    try:
        candidates = []
        tf_mod = sys.modules.get("tensorflow")
        if tf_mod is not None and hasattr(tf_mod, "keras") and hasattr(tf_mod.keras, "Model"):
            candidates.append(tf_mod.keras.Model)
        keras_mod = sys.modules.get("keras")
        if keras_mod is not None and hasattr(keras_mod, "Model"):
            candidates.append(keras_mod.Model)
        for mod_name in ("tensorflow.keras.models", "keras.models", "keras.src.models.model"):
            mod = sys.modules.get(mod_name)
            if mod and hasattr(mod, "Model"):
                candidates.append(mod.Model)

        for model_cls in candidates:
            if getattr(model_cls, "_modelpilot_patched", False):
                continue
            orig_save = model_cls.save

            def make_wrapped(fn):
                def wrapped_save(self, filepath, *args, **kwargs):
                    res = fn(self, filepath, *args, **kwargs)
                    if isinstance(filepath, (str, Path)):
                        _register_saved_model(filepath, "Keras")
                    return res

                return wrapped_save

            model_cls.save = make_wrapped(orig_save)
            model_cls._modelpilot_patched = True
    except Exception:
        pass


class Task:
    """ModelPilot Control Plane & Tracking Task."""

    TaskTypes = TaskTypes
    _report_subprocess_enabled = False
    _current_task: Optional["Task"] = None
    _lock = threading.RLock()

    def __init__(self, data: Dict[str, Any], auto_output_enabled: bool = False):
        self._client = get_backend_client()
        self._data = dict(data)
        self._logger: Optional[Logger] = None
        self._session: Optional[Session] = None
        self._auto_output_enabled = auto_output_enabled
        self._model_label_enum: Optional[Dict[str, Any]] = None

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
    def status(self) -> str:
        return self._data.get("status", "created")

    @property
    def task_type(self) -> str:
        return self._data.get("task_type", "training")

    @property
    def tags(self) -> List[str]:
        return list(self._data.get("tags") or [])

    @property
    def system_tags(self) -> List[str]:
        return list(self._data.get("system_tags") or [])

    @property
    def artifacts(self) -> Dict[str, ArtifactProxy]:
        raw = self._data.get("artifacts") or {}
        return {k: ArtifactProxy(v) for k, v in raw.items()}

    @property
    def session(self) -> Session:
        if self._session is None:
            self._session = Session(self._client)
        return self._session

    @classmethod
    def current_task(cls) -> Optional["Task"]:
        return cls._current_task

    @classmethod
    def create(
        cls,
        project_name: Optional[str] = None,
        task_name: Optional[str] = None,
        task_type: str = "service",
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
    ) -> "Task":
        client = get_backend_client()
        data = client.create_task(
            name=task_name or "Serving Service",
            project_name=project_name or "DevOps",
            task_type=task_type or "service",
            tags=tags or [],
            system_tags=system_tags or [],
        )
        return cls(data)

    @classmethod
    def init(
        cls,
        project_name: Optional[str] = None,
        task_name: Optional[str] = None,
        task_type: str = "training",
        continue_last_task: Union[bool, str, None] = False,
        output_uri: Union[bool, str, None] = None,
        auto_connect_frameworks: bool = True,
    ) -> "Task":
        client = get_backend_client()
        output_dest = ""
        auto_output = False
        if output_uri is True:
            auto_output = True
        elif isinstance(output_uri, str) and output_uri.strip():
            output_dest = output_uri.strip()
            auto_output = True

        data = client.init_task(
            project_name=project_name or "Default",
            task_name=task_name or "Task",
            task_type=str(task_type or "training"),
            continue_last_task=continue_last_task,
            output_destination=output_dest,
        )
        task = cls(data, auto_output_enabled=auto_output)
        with cls._lock:
            cls._current_task = task
        if auto_connect_frameworks:
            _install_framework_hooks()
        return task

    @classmethod
    def get_task(cls, task_id: str) -> Optional["Task"]:
        if not task_id:
            return None
        client = get_backend_client()
        data = client.get_task(task_id)
        if not data:
            return None
        return cls(data)

    @classmethod
    def query_tasks(
        cls,
        task_name: Optional[str] = None,
        project_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        additional_return_fields: Optional[List[str]] = None,
        task_filter: Optional[Dict[str, Any]] = None,
    ) -> Union[List[str], List[Dict[str, Any]]]:
        client = get_backend_client()
        return client.query_tasks(
            task_name=task_name,
            project_name=project_name,
            tags=tags,
            task_filter=task_filter,
            additional_return_fields=additional_return_fields,
        )

    @classmethod
    def _get_project_name(cls, project_id: str) -> str:
        client = get_backend_client()
        return client.get_project_name(project_id)

    def reload(self) -> "Task":
        data = self._client.get_task(self.id)
        if not data:
            raise ValueError(f"Task ID '{self.id}' not found")
        self._data = data
        return self

    def get_project_name(self) -> str:
        return self._data.get("project_name") or self._client.get_project_name(self.project)

    def get_output_destination(self) -> str:
        return self._data.get("output_destination") or ""

    def get_logger(self) -> Logger:
        if self._logger is None:
            self._logger = Logger(task_id=self.id, client=self._client)
        return self._logger

    def flush(self, wait_for_uploads: bool = True) -> bool:
        return True

    def started(self, force: bool = False) -> None:
        self._data = self._client.update_task(self.id, status="in_progress")

    def mark_started(self, force: bool = False) -> None:
        self.started(force=force)

    def set_tags(self, tags: List[str]) -> None:
        self._data = self._client.update_task(self.id, tags=list(tags or []))

    def set_system_tags(self, tags: List[str]) -> None:
        merged = list(dict.fromkeys(list(self.system_tags) + list(tags or [])))
        self._data = self._client.update_task(self.id, system_tags=merged)

    def set_parameter(
        self,
        name: str,
        value: Any,
        value_type: Optional[str] = None,
        description: Optional[str] = None,
    ) -> None:
        if "/" in str(name):
            section, key = str(name).split("/", 1)
        else:
            section, key = "General", str(name)
        self._data = self._client.update_task(
            self.id,
            parameters={section: {key: value}},
        )

    def get_parameters_as_dict(self) -> Dict[str, Any]:
        return dict(self._data.get("parameters") or {})

    def set_configuration_object(self, name: str, config_dict: dict) -> None:
        self._data = self._client.update_task(
            self.id,
            configurations={str(name): config_dict if config_dict is not None else {}},
        )

    def get_configuration_object_as_dict(self, name: str) -> Dict[str, Any]:
        configs = self._data.get("configurations") or {}
        val = configs.get(name)
        return dict(val) if isinstance(val, dict) else {}

    def upload_artifact(
        self,
        name: str,
        artifact_object: Union[str, Path],
        wait_on_upload: bool = True,
    ) -> Dict[str, Any]:
        meta = self._client.upload_artifact(self.id, name, artifact_object)
        self.reload()
        return meta

    def set_input_model(self, model_id: str, name: Optional[str] = None) -> None:
        if not model_id:
            return
        key = name or model_id
        self._data = self._client.update_task(self.id, input_models={key: model_id})

    def delete_input_models(self, names: List[str]) -> None:
        if not names:
            return
        self._data = self._client.update_task(self.id, delete_input_model_names=list(names))

    def ping(self) -> None:
        self._client.ping_task(self.id)

    def _get_runtime_properties(self) -> Dict[str, Any]:
        return dict(self._data.get("runtime_properties") or {})

    def _set_runtime_properties(self, runtime_properties: Dict[str, Any]) -> None:
        self._data = self._client.update_task(self.id, runtime_properties=dict(runtime_properties or {}))

    def get_app_server(self) -> str:
        return get_config().web_host

    def _get_app_server(self) -> str:
        return self.get_app_server()

    def set_model_label_enumeration(self, labels: Dict[str, Any]) -> None:
        self._model_label_enum = dict(labels or {})
