import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from modelpilot.core.client import HttpBackendClient, LocalBackendClient, get_backend_client
from modelpilot.core.config import get_config
from modelpilot.core.utils import extract_zip, get_http_session_with_retry


class Artifacts:
    _hash_block_size = 65536


class StorageManager:
    """Downloads, caches, extracts, and uploads files for ModelPilot."""

    @staticmethod
    def _cache_path_for(remote_url: str, cache_dir: Optional[Path] = None) -> Path:
        cfg = get_config()
        base_cache = Path(cache_dir) if cache_dir else cfg.cache_dir
        base_cache.mkdir(parents=True, exist_ok=True)
        url_hash = hashlib.sha256(remote_url.encode("utf-8")).hexdigest()[:24]
        parsed = urlparse(remote_url)
        raw_name = Path(parsed.path or remote_url).name or "artifact.bin"
        return base_cache / url_hash / raw_name

    @classmethod
    def get_local_copy(
        cls,
        remote_url: str,
        extract_archive: bool = True,
        force_download: bool = False,
        cache_dir: Optional[str] = None,
    ) -> Optional[str]:
        if not remote_url:
            return None

        url = str(remote_url)
        cache_root = Path(cache_dir).expanduser() if cache_dir else get_config().cache_dir

        if url.startswith("file://"):
            local = Path(url[len("file://"):]).expanduser().resolve()
            return cls._maybe_extract(local, extract_archive=extract_archive) if local.exists() else None

        if not url.startswith(("modelpilot://", "http://", "https://", "s3://", "gs://", "azure://")):
            local = Path(url).expanduser().resolve()
            return cls._maybe_extract(local, extract_archive=extract_archive) if local.exists() else None

        target_file = cls._cache_path_for(url, cache_dir=cache_root)

        if force_download or not target_file.exists():
            target_file.parent.mkdir(parents=True, exist_ok=True)
            if url.startswith("modelpilot://"):
                client = get_backend_client()
                if isinstance(client, LocalBackendClient):
                    resolved = client.resolve_local_file(url)
                    if resolved is None or not resolved.exists():
                        return None
                    shutil.copy2(resolved, target_file)
                elif isinstance(client, HttpBackendClient):
                    client.download_file_to(url, target_file)
            elif url.startswith(("http://", "https://")):
                session = get_http_session_with_retry()
                resp = session.get(url, stream=True, timeout=120)
                resp.raise_for_status()
                tmp = target_file.with_suffix(target_file.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(target_file)
            elif url.startswith("s3://"):
                cls._download_s3(url, target_file)
            elif url.startswith("gs://"):
                cls._download_gs(url, target_file)
            elif url.startswith("azure://"):
                cls._download_azure(url, target_file)

        if not target_file.exists():
            return None
        return cls._maybe_extract(target_file, extract_archive=extract_archive)

    @classmethod
    def _maybe_extract(cls, file_path: Path, extract_archive: bool) -> str:
        if extract_archive and file_path.is_file() and zipfile.is_zipfile(file_path):
            extracted_dir = file_path.parent / f"{file_path.stem}_extracted"
            if not extracted_dir.exists():
                extract_zip(file_path, extracted_dir)
            return str(extracted_dir)
        return str(file_path)

    @classmethod
    def upload_file(cls, local_file: str, remote_url: str) -> str:
        src = Path(local_file).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Local file '{local_file}' does not exist")

        dest = str(remote_url)
        if dest.startswith("file://") or not dest.startswith(("s3://", "gs://", "azure://", "http://", "https://", "modelpilot://")):
            base = Path(dest[len("file://"):] if dest.startswith("file://") else dest).expanduser().resolve()
            if base.is_dir() or dest.endswith("/"):
                base.mkdir(parents=True, exist_ok=True)
                target = base / src.name
            else:
                base.parent.mkdir(parents=True, exist_ok=True)
                target = base
            shutil.copy2(src, target)
            return f"file://{target.as_posix()}"

        if dest.startswith("s3://"):
            return cls._upload_s3(src, dest)
        if dest.startswith("gs://"):
            return cls._upload_gs(src, dest)
        if dest.startswith("azure://"):
            return cls._upload_azure(src, dest)
        raise ValueError(f"Unsupported upload destination URI: {remote_url}")

    @staticmethod
    def _download_s3(url: str, target: Path) -> None:
        try:
            import boto3
        except ImportError as ex:
            raise ImportError("boto3 is required to download from s3:// URLs") from ex
        parsed = urlparse(url)
        boto3.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(target))

    @staticmethod
    def _upload_s3(src: Path, remote_url: str) -> str:
        try:
            import boto3
        except ImportError as ex:
            raise ImportError("boto3 is required to upload to s3:// URLs") from ex
        parsed = urlparse(remote_url)
        key = parsed.path.lstrip("/")
        if not key or key.endswith("/"):
            key = f"{key}{src.name}"
        boto3.client("s3").upload_file(str(src), parsed.netloc, key)
        return f"s3://{parsed.netloc}/{key}"

    @staticmethod
    def _download_gs(url: str, target: Path) -> None:
        try:
            from google.cloud import storage
        except ImportError as ex:
            raise ImportError("google-cloud-storage is required to download from gs:// URLs") from ex
        parsed = urlparse(url)
        bucket = storage.Client().bucket(parsed.netloc)
        bucket.blob(parsed.path.lstrip("/")).download_to_filename(str(target))

    @staticmethod
    def _upload_gs(src: Path, remote_url: str) -> str:
        try:
            from google.cloud import storage
        except ImportError as ex:
            raise ImportError("google-cloud-storage is required to upload to gs:// URLs") from ex
        parsed = urlparse(remote_url)
        key = parsed.path.lstrip("/")
        if not key or key.endswith("/"):
            key = f"{key}{src.name}"
        bucket = storage.Client().bucket(parsed.netloc)
        bucket.blob(key).upload_from_filename(str(src))
        return f"gs://{parsed.netloc}/{key}"

    @staticmethod
    def _download_azure(url: str, target: Path) -> None:
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError as ex:
            raise ImportError("azure-storage-blob is required to download from azure:// URLs") from ex
        import os

        account = os.environ.get("AZURE_STORAGE_ACCOUNT", "")
        key = os.environ.get("AZURE_STORAGE_KEY", "")
        parsed = urlparse(url)
        client = BlobServiceClient(account_url=f"https://{account}.blob.core.windows.net", credential=key)
        blob = client.get_blob_client(container=parsed.netloc, blob=parsed.path.lstrip("/"))
        with target.open("wb") as fh:
            fh.write(blob.download_blob().readall())

    @staticmethod
    def _upload_azure(src: Path, remote_url: str) -> str:
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError as ex:
            raise ImportError("azure-storage-blob is required to upload to azure:// URLs") from ex
        import os

        account = os.environ.get("AZURE_STORAGE_ACCOUNT", "")
        key = os.environ.get("AZURE_STORAGE_KEY", "")
        parsed = urlparse(remote_url)
        blob_name = parsed.path.lstrip("/")
        if not blob_name or blob_name.endswith("/"):
            blob_name = f"{blob_name}{src.name}"
        client = BlobServiceClient(account_url=f"https://{account}.blob.core.windows.net", credential=key)
        blob = client.get_blob_client(container=parsed.netloc, blob=blob_name)
        with src.open("rb") as fh:
            blob.upload_blob(fh, overwrite=True)
        return f"azure://{parsed.netloc}/{blob_name}"
