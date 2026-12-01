import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from modelpilot.backend.store import ModelPilotStore
from modelpilot.core.config import get_config
from modelpilot.version import __version__


class ProjectCreateRequest(BaseModel):
    name: str


class TaskCreateRequest(BaseModel):
    name: str = "Serving Service"
    project_name: Optional[str] = "DevOps"
    task_type: str = "service"
    status: str = "created"
    tags: List[str] = Field(default_factory=list)
    system_tags: List[str] = Field(default_factory=list)
    output_destination: Optional[str] = ""


class TaskInitRequest(BaseModel):
    project_name: Optional[str] = "Default"
    task_name: Optional[str] = "Task"
    task_type: str = "training"
    continue_last_task: Union[bool, str, None] = False
    output_destination: Optional[str] = ""


class TaskUpdateRequest(BaseModel):
    name: Optional[str] = None
    status: Optional[str] = None
    tags: Optional[List[str]] = None
    system_tags: Optional[List[str]] = None
    parameters: Optional[Dict[str, Any]] = None
    replace_parameters: bool = False
    configurations: Optional[Dict[str, Any]] = None
    runtime_properties: Optional[Dict[str, Any]] = None
    input_models: Optional[Dict[str, str]] = None
    delete_input_model_names: Optional[List[str]] = None
    output_destination: Optional[str] = None
    comment: Optional[str] = None


class TaskEventRequest(BaseModel):
    event_type: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class ModelCreateRequest(BaseModel):
    name: str = "Model"
    project_name: Optional[str] = None
    project_id: Optional[str] = None
    task_id: Optional[str] = None
    framework: Optional[str] = ""
    tags: List[str] = Field(default_factory=list)
    system_tags: List[str] = Field(default_factory=list)
    uri: Optional[str] = ""


class ModelUpdateRequest(BaseModel):
    name: Optional[str] = None
    project_id: Optional[str] = None
    project_name: Optional[str] = None
    framework: Optional[str] = None
    uri: Optional[str] = None
    tags: Optional[List[str]] = None
    system_tags: Optional[List[str]] = None
    labels: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    ready: Optional[bool] = None
    archived: Optional[bool] = None
    file_hash: Optional[str] = None


def create_app(data_dir: Optional[Union[str, Path]] = None) -> FastAPI:
    resolved_dir = Path(data_dir) if data_dir is not None else get_config().data_dir
    store = ModelPilotStore(resolved_dir)

    def _verify_auth(
        x_modelpilot_access_key: Optional[str] = Header(default=None, alias="X-ModelPilot-Access-Key"),
        x_modelpilot_secret_key: Optional[str] = Header(default=None, alias="X-ModelPilot-Secret-Key"),
    ) -> None:
        req_auth = os.environ.get("MODELPILOT_SERVER_REQUIRE_AUTH", "0") in ("1", "true", "True", "yes")
        expected_access = (
            os.environ.get("MODELPILOT_SERVER_ACCESS_KEY")
            or os.environ.get("MODELPILOT_API_ACCESS_KEY")
            or ""
        )
        expected_secret = (
            os.environ.get("MODELPILOT_SERVER_SECRET_KEY")
            or os.environ.get("MODELPILOT_API_SECRET_KEY")
            or ""
        )
        if not req_auth and not (expected_access and expected_secret):
            return
        if req_auth and not (expected_access and expected_secret):
            # auth is required but no credential pair is configured: fail closed,
            # otherwise empty-string credentials would match the empty expected values
            raise HTTPException(status_code=401, detail="Invalid ModelPilot API credentials")
        if x_modelpilot_access_key != expected_access or x_modelpilot_secret_key != expected_secret:
            raise HTTPException(status_code=401, detail="Invalid ModelPilot API credentials")

    application = FastAPI(
        title="ModelPilot Control Plane & Model Registry",
        version=__version__,
        description="Self-hosted control plane, task store, and model registry for ModelPilot",
    )
    application.state.store = store

    @application.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "service": "modelpilot-server", "version": __version__}

    @application.get("/")
    def root_overview() -> Dict[str, Any]:
        projects = store.list_projects()
        services = store.query_tasks(
            task_filter={"type": ["service"], "status": ["created", "in_progress"]},
            additional_return_fields=["id", "name", "project", "tags", "status"],
        )
        models = store.query_models(max_results=50)
        telemetry = store.get_telemetry()
        return {
            "service": "ModelPilot Control Plane & Model Registry",
            "version": __version__,
            "projects_count": len(projects),
            "active_serving_services": services,
            "recent_models_count": len(models),
            "active_endpoints": telemetry,
        }

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    @application.post("/api/v1/projects", dependencies=[Depends(_verify_auth)])
    def get_or_create_project(req: ProjectCreateRequest) -> Dict[str, Any]:
        pid = store.get_or_create_project(req.name)
        return {"id": pid, "name": store.get_project_name(pid)}

    @application.get("/api/v1/projects", dependencies=[Depends(_verify_auth)])
    def list_projects() -> Dict[str, Any]:
        return {"projects": store.list_projects()}

    @application.get("/api/v1/projects/{project_id}", dependencies=[Depends(_verify_auth)])
    def get_project(project_id: str) -> Dict[str, Any]:
        return {"id": project_id, "name": store.get_project_name(project_id)}

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    @application.post("/api/v1/tasks", dependencies=[Depends(_verify_auth)])
    def create_task(req: TaskCreateRequest) -> Dict[str, Any]:
        return store.create_task(
            name=req.name,
            project_name=req.project_name,
            task_type=req.task_type,
            status=req.status,
            tags=req.tags,
            system_tags=req.system_tags,
            output_destination=req.output_destination,
        )

    @application.post("/api/v1/tasks/init", dependencies=[Depends(_verify_auth)])
    def init_task(req: TaskInitRequest) -> Dict[str, Any]:
        return store.init_task(
            project_name=req.project_name,
            task_name=req.task_name,
            task_type=req.task_type,
            continue_last_task=req.continue_last_task,
            output_destination=req.output_destination,
        )

    @application.get("/api/v1/tasks", dependencies=[Depends(_verify_auth)])
    def query_tasks(
        task_name: Optional[str] = Query(default=None),
        project_name: Optional[str] = Query(default=None),
        tags: Optional[List[str]] = Query(default=None),
        task_types: Optional[List[str]] = Query(default=None),
        statuses: Optional[List[str]] = Query(default=None),
        system_tags: Optional[List[str]] = Query(default=None),
        fields: Optional[List[str]] = Query(default=None),
    ) -> Dict[str, Any]:
        task_filter = {}
        if task_types:
            task_filter["type"] = task_types
        if statuses:
            task_filter["status"] = statuses
        if system_tags:
            task_filter["system_tags"] = system_tags
        items = store.query_tasks(
            task_name=task_name,
            project_name=project_name,
            tags=tags,
            task_filter=task_filter or None,
            additional_return_fields=fields,
        )
        return {"tasks": items}

    @application.get("/api/v1/tasks/{task_id}", dependencies=[Depends(_verify_auth)])
    def get_task(task_id: str) -> Dict[str, Any]:
        task = store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail=f"Task ID '{task_id}' not found")
        return task

    @application.patch("/api/v1/tasks/{task_id}", dependencies=[Depends(_verify_auth)])
    def update_task(task_id: str, req: TaskUpdateRequest) -> Dict[str, Any]:
        try:
            return store.update_task(
                task_id,
                name=req.name,
                status=req.status,
                tags=req.tags,
                system_tags=req.system_tags,
                parameters=req.parameters,
                replace_parameters=req.replace_parameters,
                configurations=req.configurations,
                runtime_properties=req.runtime_properties,
                input_models=req.input_models,
                delete_input_model_names=req.delete_input_model_names,
                output_destination=req.output_destination,
                comment=req.comment,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Task ID '{task_id}' not found")

    @application.post("/api/v1/tasks/{task_id}/ping", dependencies=[Depends(_verify_auth)])
    def ping_task(task_id: str) -> Dict[str, Any]:
        if not store.get_task(task_id):
            raise HTTPException(status_code=404, detail=f"Task ID '{task_id}' not found")
        store.ping_task(task_id)
        return {"ok": True}

    @application.post("/api/v1/tasks/{task_id}/artifacts/{artifact_name}", dependencies=[Depends(_verify_auth)])
    async def upload_artifact(
        task_id: str,
        artifact_name: str,
        file: UploadFile = File(...),
        is_archive: bool = Form(default=False),
    ) -> Dict[str, Any]:
        content = await file.read()
        try:
            return store.save_artifact_bytes(
                task_id=task_id,
                artifact_name=artifact_name,
                filename=file.filename or f"{artifact_name}.bin",
                content_bytes=content,
                is_archive=is_archive,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Task ID '{task_id}' not found")

    @application.post("/api/v1/tasks/{task_id}/events", dependencies=[Depends(_verify_auth)])
    def add_task_event(task_id: str, req: TaskEventRequest) -> Dict[str, Any]:
        if not store.get_task(task_id):
            raise HTTPException(status_code=404, detail=f"Task ID '{task_id}' not found")
        store.add_task_event(task_id, req.event_type, req.payload)
        return {"ok": True}

    @application.get("/api/v1/tasks/{task_id}/events", dependencies=[Depends(_verify_auth)])
    def get_task_events(
        task_id: str,
        event_type: Optional[str] = Query(default=None),
        limit: int = Query(default=200),
    ) -> Dict[str, Any]:
        return {"events": store.get_task_events(task_id, event_type=event_type, limit=limit)}

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    @application.post("/api/v1/models", dependencies=[Depends(_verify_auth)])
    def create_model(req: ModelCreateRequest) -> Dict[str, Any]:
        return store.create_model(
            name=req.name,
            project_name=req.project_name,
            project_id=req.project_id,
            task_id=req.task_id,
            framework=req.framework,
            tags=req.tags,
            system_tags=req.system_tags,
            uri=req.uri,
        )

    @application.get("/api/v1/models", dependencies=[Depends(_verify_auth)])
    def query_models(
        project_name: Optional[str] = Query(default=None),
        model_name: Optional[str] = Query(default=None),
        tags: Optional[List[str]] = Query(default=None),
        only_published: bool = Query(default=False),
        max_results: Optional[int] = Query(default=None),
        include_archived: bool = Query(default=False),
    ) -> Dict[str, Any]:
        models = store.query_models(
            project_name=project_name,
            model_name=model_name,
            tags=tags,
            only_published=only_published,
            max_results=max_results,
            include_archived=include_archived,
        )
        return {"models": models}

    @application.get("/api/v1/models/{model_id}", dependencies=[Depends(_verify_auth)])
    def get_model(model_id: str) -> Dict[str, Any]:
        model = store.get_model(model_id)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model ID '{model_id}' not found")
        return model

    @application.patch("/api/v1/models/{model_id}", dependencies=[Depends(_verify_auth)])
    def update_model(model_id: str, req: ModelUpdateRequest) -> Dict[str, Any]:
        try:
            return store.update_model(
                model_id,
                name=req.name,
                project_id=req.project_id,
                project_name=req.project_name,
                framework=req.framework,
                uri=req.uri,
                tags=req.tags,
                system_tags=req.system_tags,
                labels=req.labels,
                metadata=req.metadata,
                ready=req.ready,
                archived=req.archived,
                file_hash=req.file_hash,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Model ID '{model_id}' not found")

    @application.post("/api/v1/models/{model_id}/publish", dependencies=[Depends(_verify_auth)])
    def publish_model(model_id: str) -> Dict[str, Any]:
        try:
            return store.update_model(model_id, ready=True)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Model ID '{model_id}' not found")

    @application.post("/api/v1/models/{model_id}/upload", dependencies=[Depends(_verify_auth)])
    async def upload_model_weights(model_id: str, file: UploadFile = File(...)) -> Dict[str, Any]:
        content = await file.read()
        try:
            return store.save_model_bytes(
                model_id=model_id,
                filename=file.filename or "model.bin",
                content_bytes=content,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Model ID '{model_id}' not found")

    @application.get("/projects/{project_id}/models/{model_id}/output/general")
    def model_web_detail(project_id: str, model_id: str) -> Dict[str, Any]:
        model = store.get_model(model_id)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model ID '{model_id}' not found")
        return model

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    @application.get("/api/v1/files/{file_key:path}", dependencies=[Depends(_verify_auth)])
    def download_file(file_key: str):
        try:
            path = store.resolve_file_path(file_key)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid file path")
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path=str(path), filename=path.name)

    # ------------------------------------------------------------------
    # Endpoint Telemetry
    # ------------------------------------------------------------------
    @application.post("/api/v1/telemetry/endpoints", dependencies=[Depends(_verify_auth)])
    def report_telemetry(payload: Dict[str, Any]) -> Dict[str, Any]:
        return store.upsert_telemetry(payload)

    @application.get("/api/v1/telemetry/endpoints", dependencies=[Depends(_verify_auth)])
    def list_telemetry(container_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return {"endpoints": store.get_telemetry(container_id=container_id)}

    return application


app = create_app()
