import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from google.adk.models import LLMRegistry, LlmRequest
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.genai import types
from litellm import ModelResponse

from helios.config import HarnessConfig
from helios.models import Role, default_router


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize(
    ("role", "field"),
    [
        ("planner", "planner_model"),
        ("verifier", "verifier_model"),
        ("synthesizer", "synthesizer_model"),
    ],
)
def test_roles_use_their_configured_model(role: Role, field: str) -> None:
    config = HarnessConfig(
        planner_model="openai/test-planner",
        verifier_model="openai/test-verifier",
        synthesizer_model="openai/test-synthesizer",
    )
    route = default_router(config)

    for attempt in (1, 3):
        model = route(role, attempt)
        assert isinstance(model, LiteLlm)
        assert model.model == getattr(config, field)


def test_worker_escalates_by_attempt_and_then_repeats() -> None:
    first, retry = "openai/test-worker", "openai/test-retry"
    route = default_router(HarnessConfig(worker_models=(first, retry)))

    assert [route("worker", attempt).model for attempt in (1, 2, 3)] == [first, retry, retry]
    with pytest.raises(ValueError, match="attempt"):
        route("worker", 0)


async def test_litellm_gets_timeout_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    sent: dict[str, object] = {}

    class Capture(LiteLLMClient):
        async def acompletion(
            self, model: object, messages: object, tools: object, **kwargs: object
        ) -> ModelResponse:
            sent.update(kwargs, model=model)
            return ModelResponse(
                choices=[
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ]
            )

    config = HarnessConfig(
        worker_models=("openai/test-worker",), model_timeout_s=12.5, model_retries=4
    )
    model = default_router(config)("worker", 1)
    assert isinstance(model, LiteLlm)
    model.llm_client = Capture()
    request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="Hello")])])

    responses = [response async for response in model.generate_content_async(request)]

    assert len(responses) == 1
    assert sent["model"] == config.worker_models[0]
    assert sent["timeout"] == config.model_timeout_s
    assert sent["num_retries"] == config.model_retries


def test_bare_name_uses_the_adk_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = Mock(wraps=LLMRegistry.new_llm)
    monkeypatch.setattr(LLMRegistry, "new_llm", registry)
    config = HarnessConfig(planner_model="gemini-router-test")

    model = default_router(config)("planner", 1)

    registry.assert_called_once_with(config.planner_model)
    assert not isinstance(model, LiteLlm)
    assert model.model == config.planner_model


def test_no_model_names_outside_config() -> None:
    source = Path(__file__).resolve().parents[2] / "src" / "helios"
    prefixes = ("gpt-", "claude-", "gemini-")
    files = []
    for path in source.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if any(prefix in text for prefix in prefixes):
            files.append(path.relative_to(source).as_posix())

    assert sorted(files) == ["config.py"]
