"""Open the session, artifact and shared stores that the configuration names."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from google.adk.artifacts.base_artifact_service import (
    ArtifactVersion,
    BaseArtifactService,
    ensure_part,
)
from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.genai import types
from sqlalchemy.engine import make_url

from helios.config import HarnessConfig
from helios.sqlstores import SqlJobQueue, SqlStores

_DEV_DB = "sqlite+aiosqlite:///helios.db"
_TEXT = "helios-text"


class S3ArtifactService(BaseArtifactService):
    """Artifacts in S3 or a compatible store. Uses ``boto3`` and its usual credential chain.

    Versions are numbered from 0 and written with ``If-None-Match``, so two writers can never
    replace each other's object.
    """

    def __init__(self, bucket: str, prefix: str = "", *, client: Any = None) -> None:
        self._bucket = bucket
        self._prefix = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
        if client is None:
            config = import_module("botocore.config").Config(
                connect_timeout=10, read_timeout=60, retries={"mode": "standard", "max_attempts": 4}
            )
            client = import_module("boto3").client("s3", config=config)
        self._client = client

    def _folder(self, app_name: str, user_id: str, session_id: str | None) -> str:
        # Quoting keeps a "/" in an ID from reaching into somebody else's folder.
        parts = [quote(part, safe="") for part in (app_name, user_id)]
        scope = "user" if session_id is None else f"session/{quote(session_id, safe='')}"
        return f"{self._prefix}{'/'.join(parts)}/{scope}/"

    def _key(self, app_name: str, user_id: str, session_id: str | None, filename: str) -> str:
        if filename.startswith("user:"):
            session_id = None
        elif session_id is None:
            raise ValueError("a session ID is required for this artifact")
        return f"{self._folder(app_name, user_id, session_id)}{quote(filename, safe='')}/"

    def _keys(self, prefix: str) -> list[str]:
        pages = self._client.get_paginator("list_objects_v2").paginate(
            Bucket=self._bucket, Prefix=prefix
        )
        return [item["Key"] for page in pages for item in page.get("Contents", [])]

    def _versions(self, key: str) -> list[int]:
        suffixes = (item[len(key) :] for item in self._keys(key))
        return sorted(int(suffix) for suffix in suffixes if suffix.isdecimal())

    @staticmethod
    def _error_code(error: Exception) -> str:
        response = getattr(error, "response", None)
        return str(response.get("Error", {}).get("Code", "")) if isinstance(response, dict) else ""

    def _save(self, key: str, body: bytes, mime_type: str, metadata: dict[str, str]) -> int:
        versions = self._versions(key)
        version = versions[-1] + 1 if versions else 0
        for _ in range(10):
            try:
                self._client.put_object(
                    Bucket=self._bucket,
                    Key=f"{key}{version}",
                    Body=body,
                    ContentType=mime_type,
                    Metadata=metadata,
                    IfNoneMatch="*",
                )
            except Exception as exc:
                if self._error_code(exc) not in (
                    "PreconditionFailed",
                    "ConditionalRequestConflict",
                    "412",
                    "409",
                ):
                    raise
                version += 1
            else:
                return version
        raise OSError("too many writers are saving this artifact")

    async def save_artifact(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        artifact: types.Part | dict[str, Any],
        session_id: str | None = None,
        custom_metadata: dict[str, Any] | None = None,
    ) -> int:
        part = ensure_part(artifact)
        metadata = {str(key): str(value) for key, value in (custom_metadata or {}).items()}
        if part.text is not None:
            body, mime_type = part.text.encode("utf-8"), "text/plain; charset=utf-8"
            metadata[_TEXT] = "true"
        elif part.inline_data is not None and part.inline_data.data is not None:
            body = part.inline_data.data
            mime_type = part.inline_data.mime_type or "application/octet-stream"
        else:
            raise ValueError("only text and inline data can be stored")
        key = self._key(app_name, user_id, session_id, filename)
        return await asyncio.to_thread(self._save, key, body, mime_type, metadata)

    async def load_artifact(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: str | None = None,
        version: int | None = None,
    ) -> types.Part | None:
        key = self._key(app_name, user_id, session_id, filename)

        def load() -> types.Part | None:
            chosen = version
            if chosen is None:
                versions = self._versions(key)
                if not versions:
                    return None
                chosen = versions[-1]
            try:
                item = self._client.get_object(Bucket=self._bucket, Key=f"{key}{chosen}")
            except Exception as exc:
                if self._error_code(exc) in ("NoSuchKey", "404"):
                    return None
                raise
            with item["Body"] as stream:
                body = stream.read()
            if item.get("Metadata", {}).get(_TEXT) == "true":
                return types.Part(text=body.decode("utf-8"))
            return types.Part.from_bytes(data=body, mime_type=item["ContentType"])

        return await asyncio.to_thread(load)

    async def list_artifact_keys(
        self, *, app_name: str, user_id: str, session_id: str | None = None
    ) -> list[str]:
        folders = [self._folder(app_name, user_id, None)]
        if session_id is not None:
            folders.append(self._folder(app_name, user_id, session_id))

        def find() -> list[str]:
            return sorted(
                {
                    unquote(key[len(folder) :].partition("/")[0])
                    for folder in folders
                    for key in self._keys(folder)
                }
            )

        return await asyncio.to_thread(find)

    async def delete_artifact(
        self, *, app_name: str, user_id: str, filename: str, session_id: str | None = None
    ) -> None:
        key = self._key(app_name, user_id, session_id, filename)

        def remove() -> None:
            for item in self._keys(key):
                self._client.delete_object(Bucket=self._bucket, Key=item)

        await asyncio.to_thread(remove)

    async def list_versions(
        self, *, app_name: str, user_id: str, filename: str, session_id: str | None = None
    ) -> list[int]:
        key = self._key(app_name, user_id, session_id, filename)
        return await asyncio.to_thread(self._versions, key)

    async def list_artifact_versions(
        self, *, app_name: str, user_id: str, filename: str, session_id: str | None = None
    ) -> list[ArtifactVersion]:
        found = []
        for version in await self.list_versions(
            app_name=app_name, user_id=user_id, filename=filename, session_id=session_id
        ):
            item = await self.get_artifact_version(
                app_name=app_name,
                user_id=user_id,
                filename=filename,
                session_id=session_id,
                version=version,
            )
            if item is not None:
                found.append(item)
        return found

    async def get_artifact_version(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: str | None = None,
        version: int | None = None,
    ) -> ArtifactVersion | None:
        key = self._key(app_name, user_id, session_id, filename)

        def head() -> ArtifactVersion | None:
            chosen = version
            if chosen is None:
                versions = self._versions(key)
                if not versions:
                    return None
                chosen = versions[-1]
            try:
                item = self._client.head_object(Bucket=self._bucket, Key=f"{key}{chosen}")
            except Exception as exc:
                if self._error_code(exc) in ("NoSuchKey", "NotFound", "404"):
                    return None
                raise
            return ArtifactVersion(
                version=chosen,
                canonical_uri=f"s3://{self._bucket}/{key}{chosen}",
                custom_metadata={k: v for k, v in item.get("Metadata", {}).items() if k != _TEXT},
                create_time=item["LastModified"].timestamp(),
                mime_type=item.get("ContentType"),
            )

        return await asyncio.to_thread(head)


def resolve_db_url(config: HarnessConfig, override: str | None = None) -> str:
    url = override or config.db_url
    if url is None:
        if config.env != "dev":
            raise ValueError("production needs HELIOS_DB_URL, for example postgresql+asyncpg://...")
        return _DEV_DB
    return url


def _artifact_directory(db_url: str) -> Path:
    url = make_url(db_url)
    database = url.database
    if url.query.get("uri") in ("true", "1") and database is not None:
        database = database.removeprefix("file:")
    if (
        url.get_backend_name() != "sqlite"
        or not database
        or database == ":memory:"
        or url.query.get("mode") == "memory"
    ):
        raise ValueError(
            "set HELIOS_ARTIFACT_URL to s3://, gs:// or file://. Only a file-backed SQLite "
            "database has a default place for persistent artifacts"
        )
    path = Path(database)
    return path.with_name(f"{path.name}.artifacts")


def open_artifacts(url: str | None, *, db_url: str) -> BaseArtifactService:
    if url is None:
        return FileArtifactService(_artifact_directory(db_url))
    parts = urlsplit(url)
    if parts.scheme == "s3" and parts.netloc:
        return S3ArtifactService(parts.netloc, parts.path)
    if parts.scheme == "gs" and parts.netloc and not parts.path.strip("/"):
        from google.adk.artifacts.gcs_artifact_service import GcsArtifactService

        return GcsArtifactService(bucket_name=parts.netloc)
    if parts.scheme == "file" and not parts.netloc and parts.path:
        return FileArtifactService(Path(unquote(parts.path)))
    raise ValueError("the artifact URL must be s3://BUCKET/PREFIX, gs://BUCKET or file:///PATH")


@dataclass(frozen=True)
class Storage:
    sessions: BaseSessionService
    artifacts: BaseArtifactService
    stores: SqlStores
    queue: SqlJobQueue


@asynccontextmanager
async def open_storage(
    config: HarnessConfig, *, db_url: str | None = None
) -> AsyncIterator[Storage]:
    """Open everything a replica needs. Sessions and shared stores use the same database."""
    url = resolve_db_url(config, db_url)
    artifacts = await asyncio.to_thread(open_artifacts, config.artifact_url, db_url=url)
    stores = SqlStores(url)
    async with DatabaseSessionService(db_url=url) as sessions:
        try:
            # ADK creates its tables on first use, and two processes that do so at once collide.
            await stores.prepare(sessions.prepare_tables)
            yield Storage(sessions, artifacts, stores, SqlJobQueue(stores))
        finally:
            await stores.engine.dispose()
