import copy
import hashlib
import json
import os
import socket
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def merge_dicts(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `updates` into a deep copy of `base`."""
    result = copy.deepcopy(base) if isinstance(base, dict) else {}
    if not isinstance(updates, dict):
        return result
    for k, v in updates.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_dicts(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def cast_str_to_bool(value: Union[str, bool, int, None], strip: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value)
    if strip:
        text = text.strip()
    lowered = text.lower()
    if lowered in ("1", "true", "t", "y", "yes", "on"):
        return True
    if lowered in ("0", "false", "f", "n", "no", "off", ""):
        return False
    return bool(lowered)


def hash_dict(data: dict) -> str:
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def sha256sum(filepath: Union[str, Path], block_size: int = 65536) -> Tuple[str, int]:
    path = Path(filepath)
    digest = hashlib.sha256()
    total_size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
            total_size += len(chunk)
    return digest.hexdigest(), total_size


def get_private_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip:
                return ip
        finally:
            sock.close()
    except Exception:
        pass
    try:
        return socket.gethostbyname(socket.gethostname()) or "127.0.0.1"
    except Exception:
        return "127.0.0.1"


def get_http_session_with_retry(
    total: int = 5,
    backoff_factor: float = 0.3,
    status_forcelist: Tuple[int, ...] = (500, 502, 503, 504),
) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=total,
        read=total,
        connect=total,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["HEAD", "GET", "PUT", "POST", "PATCH", "DELETE", "OPTIONS"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def zip_directory(src_dir: Union[str, Path], dest_zip: Union[str, Path]) -> Path:
    src_path = Path(src_dir).resolve()
    dest_path = Path(dest_zip)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(src_path):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fname in sorted(files):
                if fname.endswith(".pyc"):
                    continue
                full_path = Path(root) / fname
                rel_path = full_path.relative_to(src_path)
                zf.write(full_path, arcname=rel_path.as_posix())
    return dest_path


def extract_zip(zip_path: Union[str, Path], dest_dir: Union[str, Path]) -> Path:
    zpath = Path(zip_path)
    target_root = Path(dest_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            if member_path != target_root and target_root not in member_path.parents:
                raise ValueError(f"Unsafe zip entry path detected: {member.filename}")
        zf.extractall(target_root)
    return target_root
