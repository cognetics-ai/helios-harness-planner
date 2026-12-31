from hashlib import sha256

import pytest
from google.adk.artifacts import InMemoryArtifactService
from google.genai.types import Part

from helios.artifacts import ArtifactStore
from helios.contracts import ArtifactRef


@pytest.fixture
def service() -> InMemoryArtifactService:
    return InMemoryArtifactService()


@pytest.fixture
def store(service: InMemoryArtifactService) -> ArtifactStore:
    return ArtifactStore(
        service, app_name="helios", user_id="user-1", session_id="parent", run_id="run-1"
    )


@pytest.mark.parametrize("content", ["first line\r\nsecond line\n", ""])
async def test_round_trip_and_key_format(
    store: ArtifactStore, service: InMemoryArtifactService, content: str
) -> None:
    ref = await store.put("m3.a2", "report.txt", content)

    assert ref.name == "report.txt"
    assert ref.key == "run-1.m3.a2.report.txt"
    assert await store.get(ref) == content
    assert await service.list_artifact_keys(
        app_name="helios", user_id="user-1", session_id="parent"
    ) == [ref.key]
    assert (
        await service.list_artifact_keys(app_name="helios", user_id="user-1", session_id="child")
        == []
    )


async def test_get_returns_the_referenced_version(store: ArtifactStore) -> None:
    first = await store.put("m1.a1", "report.txt", "first draft")
    second = await store.put("m1.a1", "report.txt", "second draft")

    assert first.key == second.key
    assert first.version != second.version
    assert await store.get(first) == "first draft"
    assert await store.get(second) == "second draft"


async def test_checksum_mismatch_raises(store: ArtifactStore) -> None:
    ref = await store.put("m1.a1", "report.txt", "original")
    tampered = ref.model_copy(update={"sha256": sha256(b"different").hexdigest()})

    with pytest.raises(ValueError, match="checksum mismatch"):
        await store.get(tampered)


async def test_missing_artifact_raises(store: ArtifactStore) -> None:
    ref = ArtifactRef(
        name="report.txt", key="run-1.m1.a1.report.txt", version=0, sha256="0" * 64, size=0
    )

    with pytest.raises(FileNotFoundError, match=r"run-1\.m1\.a1\.report\.txt.*version 0"):
        await store.get(ref)

    saved = await store.put("m1.a1", "report.txt", "first draft")
    missing_version = saved.model_copy(update={"version": saved.version + 1})
    with pytest.raises(FileNotFoundError, match=rf"version {missing_version.version}"):
        await store.get(missing_version)


@pytest.mark.parametrize("inline_data", [False, True], ids=["text-part", "inline-data-part"])
async def test_unicode_size_is_bytes(
    store: ArtifactStore, service: InMemoryArtifactService, inline_data: bool
) -> None:
    content = "café ☀"
    data = content.encode("utf-8")
    ref = await store.put("m1.a1", "report.txt", content)

    assert ref.size == len(data)
    assert ref.sha256 == sha256(data).hexdigest()
    if inline_data:
        version = await service.save_artifact(
            app_name="helios",
            user_id="user-1",
            session_id="parent",
            filename=ref.key,
            artifact=Part.from_bytes(data=data, mime_type="text/plain"),
        )
        ref = ref.model_copy(update={"version": version})

    assert await store.get(ref) == content
