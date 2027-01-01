import io
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.genai.types import Part

from helios.config import HarnessConfig
from helios.storage import S3ArtifactService, open_artifacts, open_storage, resolve_db_url


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    """The part of the S3 API that the service uses, with its error codes."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, Any]] = {}
        self.hide_versions = False

    def put_object(self, *, Bucket: str, Key: str, IfNoneMatch: str, **item: Any) -> None:
        assert Bucket == "bucket" and IfNoneMatch == "*"
        if Key in self.objects:
            raise _ClientError("PreconditionFailed")
        self.objects[Key] = {**item, "LastModified": datetime(2030, 1, 1, tzinfo=UTC)}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _ClientError("NoSuchKey")
        return {**self.objects[Key], "Body": io.BytesIO(self.objects[Key]["Body"])}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _ClientError("404")
        return self.objects[Key]

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        del self.objects[Key]

    def get_paginator(self, name: str) -> "FakeS3":
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket: str, Prefix: str) -> Iterator[dict[str, Any]]:
        yield {}
        if not self.hide_versions:
            for key in list(self.objects):
                if key.startswith(Prefix):
                    yield {"Contents": [{"Key": key}]}


_WHO: dict[str, Any] = {"app_name": "app", "user_id": "a/b", "session_id": "s"}


async def test_s3_artifacts_round_trip() -> None:
    client = FakeS3()
    service = S3ArtifactService("bucket", "/team/", client=client)

    for version, content in enumerate(["first", "sécond"]):
        part = Part(text=content)
        assert await service.save_artifact(**_WHO, filename="r.m1.x.txt", artifact=part) == version
    image = Part.from_bytes(data=b"\x00", mime_type="image/png")
    await service.save_artifact(
        **_WHO, filename="user:logo", artifact=image, custom_metadata={"kind": "logo"}
    )

    assert set(client.objects) == {
        "team/app/a%2Fb/session/s/r.m1.x.txt/0",
        "team/app/a%2Fb/session/s/r.m1.x.txt/1",
        "team/app/a%2Fb/user/user%3Alogo/0",
    }
    latest = await service.load_artifact(**_WHO, filename="r.m1.x.txt")
    assert latest is not None and latest.text == "sécond"
    first = await service.load_artifact(**_WHO, filename="r.m1.x.txt", version=0)
    assert first is not None and first.text == "first"
    logo = await service.load_artifact(app_name="app", user_id="a/b", filename="user:logo")
    assert logo is not None and logo.inline_data is not None and logo.inline_data.data == b"\x00"
    assert await service.list_artifact_keys(**_WHO) == ["r.m1.x.txt", "user:logo"]
    assert await service.list_versions(**_WHO, filename="r.m1.x.txt") == [0, 1]
    details = await service.list_artifact_versions(**_WHO, filename="user:logo")
    assert [(item.version, item.custom_metadata) for item in details] == [(0, {"kind": "logo"})]
    assert details[0].canonical_uri == "s3://bucket/team/app/a%2Fb/user/user%3Alogo/0"

    await service.delete_artifact(**_WHO, filename="r.m1.x.txt")
    assert await service.load_artifact(**_WHO, filename="r.m1.x.txt") is None
    assert await service.load_artifact(**_WHO, filename="r.m1.x.txt", version=3) is None
    assert await service.get_artifact_version(**_WHO, filename="r.m1.x.txt") is None
    assert await service.get_artifact_version(**_WHO, filename="user:logo", version=7) is None


async def test_s3_writers_never_replace_each_other() -> None:
    client = FakeS3()
    service = S3ArtifactService("bucket", client=client)
    await service.save_artifact(**_WHO, filename="x", artifact=Part(text="theirs"))
    client.hide_versions = True  # this writer listed before the other one wrote

    assert await service.save_artifact(**_WHO, filename="x", artifact=Part(text="ours")) == 1
    theirs = await service.load_artifact(**_WHO, filename="x", version=0)
    assert theirs is not None and theirs.text == "theirs"


async def test_s3_refuses_what_it_cannot_store() -> None:
    service = S3ArtifactService("bucket", client=FakeS3())
    with pytest.raises(ValueError, match="session ID"):
        await service.load_artifact(app_name="a", user_id="u", filename="x")
    with pytest.raises(ValueError, match="only text"):
        await service.save_artifact(**_WHO, filename="x", artifact=Part())


async def test_s3_errors_are_not_mistaken_for_missing_objects() -> None:
    client = FakeS3()

    def refuse(**_: Any) -> None:
        raise _ClientError("AccessDenied")

    client.get_object = client.head_object = client.put_object = refuse  # type: ignore[assignment,method-assign]
    service = S3ArtifactService("bucket", client=client)
    for call in (
        service.load_artifact(**_WHO, filename="x", version=0),
        service.get_artifact_version(**_WHO, filename="x", version=0),
        service.save_artifact(**_WHO, filename="x", artifact=Part(text="x")),
    ):
        with pytest.raises(_ClientError, match="AccessDenied"):
            await call


def test_production_has_no_default_database() -> None:
    with pytest.raises(ValueError, match="HELIOS_DB_URL"):
        resolve_db_url(HarnessConfig(env="prod", db_url=None))
    assert resolve_db_url(HarnessConfig(env="dev", db_url=None)).startswith("sqlite")
    assert resolve_db_url(HarnessConfig(env="prod", db_url="postgresql+asyncpg://db/x")) == (
        "postgresql+asyncpg://db/x"
    )


@pytest.mark.parametrize(
    "url", ["s3:///x", "gs://bucket/prefix", "ftp://x", "file://host/x", "relative"]
)
def test_bad_artifact_urls(url: str) -> None:
    with pytest.raises(ValueError, match="artifact URL"):
        open_artifacts(url, db_url="sqlite:///x.db")


def test_artifact_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    assert isinstance(open_artifacts("s3://bucket/p", db_url="unused"), S3ArtifactService)
    assert isinstance(open_artifacts(f"file://{tmp_path}", db_url="unused"), FileArtifactService)
    with pytest.raises(ValueError, match="HELIOS_ARTIFACT_URL"):
        open_artifacts(None, db_url="postgresql+asyncpg://db/x")


async def test_open_storage(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path / 'helios.db'}"
    async with open_storage(HarnessConfig(), db_url=url) as storage:
        await storage.sessions.create_session(app_name="a", user_id="u", session_id="s")
        await storage.stores.request("run", actor="u")
        assert await storage.stores.requested_by("run") == "u"
    assert (tmp_path / "helios.db").exists()
