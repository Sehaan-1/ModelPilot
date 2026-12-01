import json
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from modelpilot.core.utils import sha256sum


def _new_id() -> str:
    return uuid.uuid4().hex


def _safe_segment(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", str(name or "default")).strip("._")
    return cleaned or "default"


class ModelPilotStore:
    """Thread-safe and multi-process-safe SQLite + filesystem store for ModelPilot."""

    def __init__(self, data_dir: Union[str, Path]):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.files_dir = self.data_dir / "files"
        self.db_path = self.data_dir / "modelpilot.db"
        self._lock = threading.RLock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    project_id TEXT NOT NULL REFERENCES projects(id),
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    system_tags_json TEXT NOT NULL DEFAULT '[]',
                    parameters_json TEXT NOT NULL DEFAULT '{}',
                    configurations_json TEXT NOT NULL DEFAULT '{}',
                    runtime_properties_json TEXT NOT NULL DEFAULT '{}',
                    artifacts_json TEXT NOT NULL DEFAULT '{}',
                    input_models_json TEXT NOT NULL DEFAULT '{}',
                    output_destination TEXT DEFAULT '',
                    comment TEXT DEFAULT '',
                    last_ping REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    project_id TEXT NOT NULL REFERENCES projects(id),
                    task_id TEXT,
                    framework TEXT,
                    uri TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    system_tags_json TEXT NOT NULL DEFAULT '[]',
                    labels_json TEXT NOT NULL DEFAULT '{}',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    ready INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    hash TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS endpoint_telemetry (
                    id TEXT PRIMARY KEY,
                    container_id TEXT NOT NULL,
                    endpoint_name TEXT,
                    model_name TEXT,
                    model_id TEXT,
                    model_url TEXT,
                    model_source TEXT DEFAULT 'ModelPilot',
                    model_version TEXT,
                    endpoint_url TEXT,
                    preprocess_artifact TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    system_tags_json TEXT NOT NULL DEFAULT '[]',
                    input_size_json TEXT DEFAULT 'null',
                    input_type_json TEXT DEFAULT 'null',
                    requests_total INTEGER NOT NULL DEFAULT 0,
                    requests_in_flight INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    last_heartbeat REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def get_or_create_project(self, project_name: str) -> str:
        name = (project_name or "Default").strip() or "Default"
        import time

        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
            if row:
                return row["id"]
            pid = _new_id()
            conn.execute(
                "INSERT OR IGNORE INTO projects (id, name, created_at) VALUES (?, ?, ?)",
                (pid, name, now),
            )
            row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
            return row["id"]

    def get_project_name(self, project_id: str) -> str:
        if not project_id:
            return ""
        with self._connect() as conn:
            row = conn.execute("SELECT name FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row:
                return row["name"]
            # If project_id is already a project name, handle gracefully
            row_by_name = conn.execute("SELECT name FROM projects WHERE name = ?", (project_id,)).fetchone()
            return row_by_name["name"] if row_by_name else project_id

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, name, created_at FROM projects ORDER BY name ASC").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_task(row: sqlite3.Row, project_name: str = "") -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "project": row["project_id"],
            "project_name": project_name,
            "task_type": row["task_type"],
            "status": row["status"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "system_tags": json.loads(row["system_tags_json"] or "[]"),
            "parameters": json.loads(row["parameters_json"] or "{}"),
            "configurations": json.loads(row["configurations_json"] or "{}"),
            "runtime_properties": json.loads(row["runtime_properties_json"] or "{}"),
            "artifacts": json.loads(row["artifacts_json"] or "{}"),
            "input_models": json.loads(row["input_models_json"] or "{}"),
            "output_destination": row["output_destination"] or "",
            "comment": row["comment"] or "",
            "last_ping": row["last_ping"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_task(
        self,
        name: str,
        project_name: Optional[str] = None,
        task_type: str = "service",
        status: str = "created",
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
        output_destination: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time

        now = time.time()
        proj_name = (project_name or "DevOps").strip() or "DevOps"
        project_id = self.get_or_create_project(proj_name)
        task_id = _new_id()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, name, project_id, task_type, status,
                    tags_json, system_tags_json, output_destination,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    name or "Serving Service",
                    project_id,
                    task_type or "service",
                    status or "created",
                    json.dumps(list(tags or [])),
                    json.dumps(list(system_tags or [])),
                    output_destination or "",
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row, project_name=proj_name)

    def init_task(
        self,
        project_name: Optional[str] = None,
        task_name: Optional[str] = None,
        task_type: str = "training",
        continue_last_task: Union[bool, str, None] = False,
        output_destination: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time

        if isinstance(continue_last_task, str) and continue_last_task:
            existing = self.get_task(continue_last_task)
            if existing:
                return self.update_task(continue_last_task, status="in_progress")

        proj_name = (project_name or "Default").strip() or "Default"
        t_name = task_name or "Task"

        if continue_last_task is True:
            with self._connect() as conn:
                project_id = self.get_or_create_project(proj_name)
                row = conn.execute(
                    "SELECT * FROM tasks WHERE project_id = ? AND name = ? ORDER BY updated_at DESC LIMIT 1",
                    (project_id, t_name),
                ).fetchone()
                if row:
                    return self.update_task(row["id"], status="in_progress")

        task = self.create_task(
            name=t_name,
            project_name=proj_name,
            task_type=task_type or "training",
            status="in_progress",
            output_destination=output_destination,
        )
        now = time.time()
        with self._connect() as conn:
            conn.execute("UPDATE tasks SET last_ping = ? WHERE id = ?", (now, task["id"]))
        task["last_ping"] = now
        return task

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        if not task_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None
            proj_row = conn.execute("SELECT name FROM projects WHERE id = ?", (row["project_id"],)).fetchone()
            proj_name = proj_row["name"] if proj_row else ""
        return self._row_to_task(row, project_name=proj_name)

    def query_tasks(
        self,
        task_name: Optional[str] = None,
        project_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        task_filter: Optional[Dict[str, Any]] = None,
        additional_return_fields: Optional[List[str]] = None,
    ) -> Union[List[str], List[Dict[str, Any]]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.*, p.name AS project_name
                FROM tasks t
                JOIN projects p ON p.id = t.project_id
                ORDER BY t.updated_at DESC, t.created_at DESC
                """
            ).fetchall()

        tf = task_filter or {}
        allowed_types = set(tf.get("type") or [])
        allowed_statuses = set(tf.get("status") or [])
        required_sys_tags = set(tf.get("system_tags") or [])
        required_tags = set(tags or [])

        results = []
        for row in rows:
            if project_name and row["project_name"] != project_name:
                continue
            if task_name:
                try:
                    if not re.search(task_name, row["name"]):
                        continue
                except re.error:
                    if task_name not in row["name"]:
                        continue
            if allowed_types and row["task_type"] not in allowed_types:
                continue
            if allowed_statuses and row["status"] not in allowed_statuses:
                continue
            sys_tags = set(json.loads(row["system_tags_json"] or "[]"))
            if required_sys_tags and not required_sys_tags.issubset(sys_tags):
                continue
            t_tags = set(json.loads(row["tags_json"] or "[]"))
            if required_tags and not required_tags.issubset(t_tags):
                continue

            if additional_return_fields:
                full = self._row_to_task(row, project_name=row["project_name"])
                item = {
                    "id": full["id"],
                    "name": full["name"],
                    "project": full["project"],
                    "tags": full["tags"],
                    "system_tags": full["system_tags"],
                    "type": full["task_type"],
                    "status": full["status"],
                }
                for f in additional_return_fields:
                    if f not in item and f in full:
                        item[f] = full[f]
                results.append(item)
            else:
                results.append(row["id"])

        return results

    def update_task(
        self,
        task_id: str,
        *,
        name: Optional[str] = None,
        status: Optional[str] = None,
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        replace_parameters: bool = False,
        configurations: Optional[Dict[str, Any]] = None,
        runtime_properties: Optional[Dict[str, Any]] = None,
        input_models: Optional[Dict[str, str]] = None,
        delete_input_model_names: Optional[List[str]] = None,
        output_destination: Optional[str] = None,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time

        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                raise KeyError(f"Task ID '{task_id}' not found")

            cur_tags = json.loads(row["tags_json"] or "[]")
            cur_sys_tags = json.loads(row["system_tags_json"] or "[]")
            cur_params = json.loads(row["parameters_json"] or "{}")
            cur_configs = json.loads(row["configurations_json"] or "{}")
            cur_runtime = json.loads(row["runtime_properties_json"] or "{}")
            cur_input_models = json.loads(row["input_models_json"] or "{}")

            if tags is not None:
                cur_tags = list(tags)
            if system_tags is not None:
                cur_sys_tags = list(system_tags)
            if parameters is not None:
                if replace_parameters:
                    cur_params = dict(parameters)
                else:
                    for section, vals in parameters.items():
                        if isinstance(vals, dict) and isinstance(cur_params.get(section), dict):
                            cur_params[section].update(vals)
                        else:
                            cur_params[section] = vals
            if configurations is not None:
                cur_configs.update(configurations)
            if runtime_properties is not None:
                cur_runtime.update(runtime_properties)
            if input_models is not None:
                cur_input_models.update(input_models)
            if delete_input_model_names:
                for del_name in delete_input_model_names:
                    cur_input_models.pop(del_name, None)

            conn.execute(
                """
                UPDATE tasks SET
                    name = ?,
                    status = ?,
                    tags_json = ?,
                    system_tags_json = ?,
                    parameters_json = ?,
                    configurations_json = ?,
                    runtime_properties_json = ?,
                    input_models_json = ?,
                    output_destination = ?,
                    comment = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    name if name is not None else row["name"],
                    status if status is not None else row["status"],
                    json.dumps(cur_tags),
                    json.dumps(cur_sys_tags),
                    json.dumps(cur_params),
                    json.dumps(cur_configs),
                    json.dumps(cur_runtime),
                    json.dumps(cur_input_models),
                    output_destination if output_destination is not None else row["output_destination"],
                    comment if comment is not None else row["comment"],
                    now,
                    task_id,
                ),
            )
        return self.get_task(task_id)

    def ping_task(self, task_id: str) -> None:
        import time

        with self._connect() as conn:
            conn.execute("UPDATE tasks SET last_ping = ? WHERE id = ?", (time.time(), task_id))

    def save_artifact_bytes(
        self,
        task_id: str,
        artifact_name: str,
        filename: str,
        content_bytes: bytes,
        is_archive: bool = False,
    ) -> Dict[str, Any]:
        import time

        safe_art = _safe_segment(artifact_name)
        safe_file = Path(filename).name or f"{safe_art}.bin"
        rel_key = Path("artifacts") / task_id / safe_art / safe_file
        target_path = self.files_dir / rel_key
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(content_bytes)
        file_hash, file_size = sha256sum(target_path)
        now = time.time()
        artifact_meta = {
            "name": artifact_name,
            "filename": safe_file,
            "uri": f"modelpilot://files/{rel_key.as_posix()}",
            "hash": file_hash,
            "size": file_size,
            "is_archive": bool(is_archive),
            "timestamp": now,
        }
        with self._connect() as conn:
            row = conn.execute("SELECT artifacts_json FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                raise KeyError(f"Task ID '{task_id}' not found")
            artifacts = json.loads(row["artifacts_json"] or "{}")
            artifacts[artifact_name] = artifact_meta
            conn.execute(
                "UPDATE tasks SET artifacts_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(artifacts), now, task_id),
            )
        return artifact_meta

    def add_task_event(self, task_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        import time

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO task_events (task_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (task_id, event_type, json.dumps(payload, default=str), time.time()),
            )

    def get_task_events(self, task_id: str, event_type: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if event_type:
                rows = conn.execute(
                    "SELECT * FROM task_events WHERE task_id = ? AND event_type = ? ORDER BY id DESC LIMIT ?",
                    (task_id, event_type, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT ?",
                    (task_id, int(limit)),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "task_id": r["task_id"],
                "event_type": r["event_type"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in reversed(rows)
        ]

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_model(row: sqlite3.Row, project_name: str = "") -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "project": row["project_id"],
            "project_name": project_name,
            "task_id": row["task_id"],
            "framework": row["framework"] or "",
            "uri": row["uri"] or "",
            "tags": json.loads(row["tags_json"] or "[]"),
            "system_tags": json.loads(row["system_tags_json"] or "[]"),
            "labels": json.loads(row["labels_json"] or "{}"),
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "ready": bool(row["ready"]),
            "archived": bool(row["archived"]),
            "hash": row["hash"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_model(
        self,
        name: str,
        project_name: Optional[str] = None,
        project_id: Optional[str] = None,
        task_id: Optional[str] = None,
        framework: Optional[str] = None,
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
        uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time

        now = time.time()
        if project_id:
            resolved_pid = project_id
            resolved_pname = self.get_project_name(project_id)
        else:
            resolved_pname = (project_name or "Default").strip() or "Default"
            resolved_pid = self.get_or_create_project(resolved_pname)

        model_id = _new_id()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    id, name, project_id, task_id, framework, uri,
                    tags_json, system_tags_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    name or "Model",
                    resolved_pid,
                    task_id,
                    framework or "",
                    uri or "",
                    json.dumps(list(tags or [])),
                    json.dumps(list(system_tags or [])),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return self._row_to_model(row, project_name=resolved_pname)

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        if not model_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            if not row:
                return None
            proj_row = conn.execute("SELECT name FROM projects WHERE id = ?", (row["project_id"],)).fetchone()
            proj_name = proj_row["name"] if proj_row else ""
        return self._row_to_model(row, project_name=proj_name)

    @staticmethod
    def _match_model_name(pattern: str, candidate: str) -> bool:
        if not pattern:
            return True
        if pattern == candidate:
            return True
        # Support both "$name^" and "^name$" as exact match patterns
        if pattern.startswith("$") and pattern.endswith("^") and len(pattern) >= 2:
            inner = pattern[1:-1]
            return candidate == inner
        try:
            return bool(re.search(pattern, candidate))
        except re.error:
            return pattern in candidate

    def query_models(
        self,
        project_name: Optional[str] = None,
        model_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        only_published: bool = False,
        max_results: Optional[int] = None,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*, p.name AS project_name
                FROM models m
                JOIN projects p ON p.id = m.project_id
                ORDER BY m.updated_at DESC, m.created_at DESC
                """
            ).fetchall()

        req_tags = set(tags or [])
        matched = []
        for row in rows:
            if not include_archived and row["archived"]:
                continue
            if only_published and not row["ready"]:
                continue
            if project_name and row["project_name"] != project_name:
                continue
            if model_name and not self._match_model_name(model_name, row["name"]):
                continue
            m_tags = set(json.loads(row["tags_json"] or "[]"))
            if req_tags and not req_tags.issubset(m_tags):
                continue
            matched.append(self._row_to_model(row, project_name=row["project_name"]))

        # If model_name matched both exact and prefix names, prioritize exact match first while preserving recency
        if model_name and len(matched) > 1:
            matched.sort(key=lambda m: (0 if m["name"] == model_name else 1, -m["updated_at"], -m["created_at"]))

        if max_results is not None and max_results > 0:
            matched = matched[: int(max_results)]
        return matched

    def update_model(
        self,
        model_id: str,
        *,
        name: Optional[str] = None,
        project_id: Optional[str] = None,
        project_name: Optional[str] = None,
        framework: Optional[str] = None,
        uri: Optional[str] = None,
        tags: Optional[List[str]] = None,
        system_tags: Optional[List[str]] = None,
        labels: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ready: Optional[bool] = None,
        archived: Optional[bool] = None,
        file_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        import time

        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            if not row:
                raise KeyError(f"Model ID '{model_id}' not found")

            target_project_id = row["project_id"]
            if project_id:
                target_project_id = project_id
            elif project_name:
                target_project_id = self.get_or_create_project(project_name)

            cur_tags = json.loads(row["tags_json"] or "[]")
            cur_sys_tags = json.loads(row["system_tags_json"] or "[]")
            cur_labels = json.loads(row["labels_json"] or "{}")
            cur_meta = json.loads(row["metadata_json"] or "{}")

            if tags is not None:
                cur_tags = list(tags)
            if system_tags is not None:
                cur_sys_tags = list(system_tags)
            if labels is not None:
                cur_labels = dict(labels)
            if metadata is not None:
                cur_meta.update(metadata)

            conn.execute(
                """
                UPDATE models SET
                    name = ?,
                    project_id = ?,
                    framework = ?,
                    uri = ?,
                    tags_json = ?,
                    system_tags_json = ?,
                    labels_json = ?,
                    metadata_json = ?,
                    ready = ?,
                    archived = ?,
                    hash = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    name if name is not None else row["name"],
                    target_project_id,
                    framework if framework is not None else row["framework"],
                    uri if uri is not None else row["uri"],
                    json.dumps(cur_tags),
                    json.dumps(cur_sys_tags),
                    json.dumps(cur_labels),
                    json.dumps(cur_meta),
                    int(ready) if ready is not None else row["ready"],
                    int(archived) if archived is not None else row["archived"],
                    file_hash if file_hash is not None else row["hash"],
                    now,
                    model_id,
                ),
            )
        return self.get_model(model_id)

    def save_model_bytes(self, model_id: str, filename: str, content_bytes: bytes) -> Dict[str, Any]:
        safe_file = Path(filename).name or "model.bin"
        rel_key = Path("models") / model_id / safe_file
        target_path = self.files_dir / rel_key
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(content_bytes)
        file_hash, _ = sha256sum(target_path)
        uri = f"modelpilot://files/{rel_key.as_posix()}"
        return self.update_model(model_id, uri=uri, file_hash=file_hash)

    def resolve_file_path(self, file_key: str) -> Path:
        clean_key = str(file_key).lstrip("/")
        candidate = (self.files_dir / clean_key).resolve()
        files_root = self.files_dir.resolve()
        if candidate != files_root and files_root not in candidate.parents:
            raise ValueError(f"Invalid file key path: {file_key}")
        return candidate

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------
    def upsert_telemetry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import time

        now = time.time()
        container_id = str(payload.get("container_id") or "default")
        endpoint_url = str(payload.get("endpoint_url") or payload.get("endpoint_name") or "")
        tid = f"{container_id}:{endpoint_url}"
        action = payload.get("action", "register")

        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM endpoint_telemetry WHERE id = ?", (tid,)).fetchone()
            if action == "stop":
                if existing:
                    conn.execute(
                        "UPDATE endpoint_telemetry SET status = 'stopped', updated_at = ? WHERE id = ?",
                        (now, tid),
                    )
                return {"id": tid, "status": "stopped"}

            req_delta = int(payload.get("requests_delta") or 0)
            in_flight_delta = int(payload.get("in_flight_delta") or 0)

            if existing:
                total = max(0, int(existing["requests_total"]) + req_delta)
                in_flight = max(0, int(existing["requests_in_flight"]) + in_flight_delta)
                conn.execute(
                    """
                    UPDATE endpoint_telemetry SET
                        endpoint_name = COALESCE(?, endpoint_name),
                        model_name = COALESCE(?, model_name),
                        model_id = COALESCE(?, model_id),
                        model_url = COALESCE(?, model_url),
                        model_source = COALESCE(?, model_source),
                        model_version = COALESCE(?, model_version),
                        preprocess_artifact = COALESCE(?, preprocess_artifact),
                        tags_json = COALESCE(?, tags_json),
                        system_tags_json = COALESCE(?, system_tags_json),
                        input_size_json = COALESCE(?, input_size_json),
                        input_type_json = COALESCE(?, input_type_json),
                        requests_total = ?,
                        requests_in_flight = ?,
                        status = 'active',
                        last_heartbeat = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload.get("endpoint_name"),
                        payload.get("model_name"),
                        payload.get("model"),
                        payload.get("model_url"),
                        payload.get("model_source"),
                        payload.get("model_version"),
                        payload.get("preprocess_artifact"),
                        json.dumps(payload["tags"]) if "tags" in payload and payload["tags"] is not None else None,
                        json.dumps(payload["system_tags"]) if "system_tags" in payload and payload["system_tags"] is not None else None,
                        json.dumps(payload["input_size"]) if "input_size" in payload else None,
                        json.dumps(payload["input_type"]) if "input_type" in payload else None,
                        total,
                        in_flight,
                        now,
                        now,
                        tid,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO endpoint_telemetry (
                        id, container_id, endpoint_name, model_name, model_id,
                        model_url, model_source, model_version, endpoint_url, preprocess_artifact,
                        tags_json, system_tags_json, input_size_json, input_type_json,
                        requests_total, requests_in_flight, status, last_heartbeat, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                    """,
                    (
                        tid,
                        container_id,
                        payload.get("endpoint_name"),
                        payload.get("model_name"),
                        payload.get("model"),
                        payload.get("model_url"),
                        payload.get("model_source") or "ModelPilot",
                        payload.get("model_version"),
                        endpoint_url,
                        payload.get("preprocess_artifact"),
                        json.dumps(payload.get("tags") or []),
                        json.dumps(payload.get("system_tags") or []),
                        json.dumps(payload.get("input_size")),
                        json.dumps(payload.get("input_type")),
                        max(0, req_delta),
                        max(0, in_flight_delta),
                        now,
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM endpoint_telemetry WHERE id = ?", (tid,)).fetchone()
        return self._row_to_telemetry(row)

    @staticmethod
    def _row_to_telemetry(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "container_id": row["container_id"],
            "endpoint_name": row["endpoint_name"],
            "model_name": row["model_name"],
            "model_id": row["model_id"],
            "model_url": row["model_url"],
            "model_source": row["model_source"],
            "model_version": row["model_version"],
            "endpoint_url": row["endpoint_url"],
            "preprocess_artifact": row["preprocess_artifact"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "system_tags": json.loads(row["system_tags_json"] or "[]"),
            "input_size": json.loads(row["input_size_json"] or "null"),
            "input_type": json.loads(row["input_type_json"] or "null"),
            "requests_total": row["requests_total"],
            "requests_in_flight": row["requests_in_flight"],
            "status": row["status"],
            "last_heartbeat": row["last_heartbeat"],
            "updated_at": row["updated_at"],
        }

    def get_telemetry(self, container_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if container_id:
                rows = conn.execute(
                    "SELECT * FROM endpoint_telemetry WHERE container_id = ? ORDER BY updated_at DESC",
                    (container_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM endpoint_telemetry ORDER BY updated_at DESC").fetchall()
        return [self._row_to_telemetry(r) for r in rows]
