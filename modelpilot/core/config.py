import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ModelPilotConfig:
    api_host: str
    web_host: str
    files_host: str
    access_key: str
    secret_key: str
    data_dir: Path
    cache_dir: Path
    config_file: Optional[Path]

    @property
    def is_remote(self) -> bool:
        return bool(self.api_host and self.api_host.startswith(("http://", "https://")))


_cached_fingerprint = None
_cached_config: Optional[ModelPilotConfig] = None


def _load_config_file(path: Path) -> dict:
    if not path.exists() or not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    try:
        from .hocon import ConfigFactory
        parsed = ConfigFactory.parse_string(text).as_plain_ordered_dict()
        if isinstance(parsed, dict):
            return dict(parsed)
    except Exception:
        pass
    return {}


def _env_fingerprint() -> tuple:
    return (
        os.environ.get("MODELPILOT_API_HOST", ""),
        os.environ.get("MODELPILOT_WEB_HOST", ""),
        os.environ.get("MODELPILOT_FILES_HOST", ""),
        os.environ.get("MODELPILOT_API_ACCESS_KEY", ""),
        os.environ.get("MODELPILOT_API_SECRET_KEY", ""),
        os.environ.get("MODELPILOT_DATA_DIR", ""),
        os.environ.get("MODELPILOT_CACHE_DIR", ""),
        os.environ.get("MODELPILOT_CONFIG_FILE", ""),
        os.environ.get("HOME", ""),
    )


def reset_config_cache() -> None:
    global _cached_fingerprint, _cached_config
    _cached_fingerprint = None
    _cached_config = None


def get_config() -> ModelPilotConfig:
    global _cached_fingerprint, _cached_config
    fp = _env_fingerprint()
    if _cached_config is not None and _cached_fingerprint == fp:
        return _cached_config

    home_dir = Path(os.environ.get("HOME") or Path.home())
    default_conf = home_dir / "modelpilot.conf"
    conf_env = os.environ.get("MODELPILOT_CONFIG_FILE")
    conf_path = Path(conf_env).expanduser() if conf_env else default_conf
    file_data = _load_config_file(conf_path) if conf_path.exists() else {}

    api_section = file_data.get("api") if isinstance(file_data.get("api"), dict) else {}
    creds_section = api_section.get("credentials") if isinstance(api_section.get("credentials"), dict) else {}

    api_host = (
        os.environ.get("MODELPILOT_API_HOST")
        or api_section.get("api_server")
        or file_data.get("api_host")
        or ""
    ).strip().rstrip("/")
    if api_host.lower() == "local":
        api_host = ""

    web_host = (
        os.environ.get("MODELPILOT_WEB_HOST")
        or api_section.get("web_server")
        or file_data.get("web_host")
        or api_host
        or "http://127.0.0.1:8008"
    ).strip().rstrip("/")

    files_host = (
        os.environ.get("MODELPILOT_FILES_HOST")
        or api_section.get("files_server")
        or file_data.get("files_host")
        or api_host
    ).strip().rstrip("/")

    access_key = (
        os.environ.get("MODELPILOT_API_ACCESS_KEY")
        or creds_section.get("access_key")
        or file_data.get("access_key")
        or ""
    ).strip()

    secret_key = (
        os.environ.get("MODELPILOT_API_SECRET_KEY")
        or creds_section.get("secret_key")
        or file_data.get("secret_key")
        or ""
    ).strip()

    default_data_dir = home_dir / ".modelpilot" / "data"
    data_dir = Path(
        os.environ.get("MODELPILOT_DATA_DIR")
        or file_data.get("data_dir")
        or default_data_dir
    ).expanduser()

    default_cache_dir = home_dir / ".modelpilot" / "cache"
    cache_dir = Path(
        os.environ.get("MODELPILOT_CACHE_DIR")
        or file_data.get("cache_dir")
        or default_cache_dir
    ).expanduser()

    cfg = ModelPilotConfig(
        api_host=api_host,
        web_host=web_host,
        files_host=files_host,
        access_key=access_key,
        secret_key=secret_key,
        data_dir=data_dir,
        cache_dir=cache_dir,
        config_file=conf_path if conf_path.exists() else None,
    )
    _cached_fingerprint = fp
    _cached_config = cfg
    return cfg
