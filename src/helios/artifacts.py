"""Versioned text artifacts stored in the parent session."""

from hashlib import sha256

from google.adk.artifacts import BaseArtifactService
from google.genai.types import Part

from helios.contracts import ArtifactRef
from helios.errors import RecoverableFault, describe


class ArtifactStore:
    def __init__(
        self,
        service: BaseArtifactService,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        run_id: str,
    ) -> None:
        self._service = service
        self._app_name = app_name
        self._user_id = user_id
        self._session_id = session_id
        self._run_id = run_id

    async def put(self, scope: str, name: str, content: str) -> ArtifactRef:
        key = f"{self._run_id}.{scope}.{name}"
        data = content.encode("utf-8")
        try:
            version = await self._service.save_artifact(
                app_name=self._app_name,
                user_id=self._user_id,
                session_id=self._session_id,
                filename=key,
                artifact=Part.from_text(text=content),
            )
        except Exception as exc:
            raise RecoverableFault(f"artifact storage failed on save: {describe(exc)}") from exc
        return ArtifactRef(
            name=name, key=key, version=version, sha256=sha256(data).hexdigest(), size=len(data)
        )

    async def get(self, ref: ArtifactRef) -> str:
        try:
            part = await self._service.load_artifact(
                app_name=self._app_name,
                user_id=self._user_id,
                session_id=self._session_id,
                filename=ref.key,
                version=ref.version,
            )
        except Exception as exc:
            raise RecoverableFault(f"artifact storage failed on load: {describe(exc)}") from exc
        label = f"artifact {ref.key!r} version {ref.version}"
        if part is None:
            raise FileNotFoundError(f"{label} not found")

        if part.text is not None:
            data = part.text.encode("utf-8")
        elif part.inline_data is not None and part.inline_data.data is not None:
            data = part.inline_data.data
        else:
            raise ValueError(f"{label} has no text payload")

        if sha256(data).hexdigest() != ref.sha256:
            raise ValueError(f"{label} checksum mismatch")
        return data.decode("utf-8")
