"""Behaviour of ADK's MCP tools that ``helios.capabilities.mcp`` relies on. See SPEC.md, M1 to M4.

These rows are in their own file because they need the ``mcp`` extra.
"""

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from google.adk.models import LlmRequest
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.genai import types

pytest.importorskip("mcp")

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters

from helios.capabilities.mcp import _NoContext

_SERVER = str(Path(__file__).resolve().parents[1] / "support" / "mcp_server.py")


@pytest.fixture
async def tools() -> AsyncIterator[dict[str, BaseTool]]:
    toolset = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(command=sys.executable, args=[_SERVER]), timeout=30
        )
    )
    yield {tool.name: tool for tool in await toolset.get_tools()}
    await toolset.close()


async def _call(tool: BaseTool, **args: Any) -> Any:
    context: Any = _NoContext()
    return await tool.run_async(args=args, tool_context=context)


async def test_m1_remote_schema_is_plain_json_schema(tools: dict[str, BaseTool]) -> None:
    declaration = tools["add"]._get_declaration()
    assert declaration is not None and isinstance(declaration.parameters_json_schema, dict)
    assert set(declaration.parameters_json_schema["properties"]) == {"a", "b"}
    assert tools["add"].description == "Add two numbers."


async def test_m2_tools_run_without_an_agent_and_in_parallel(tools: dict[str, BaseTool]) -> None:
    results = await asyncio.gather(*(_call(tools["add"], a=n, b=1) for n in range(3)))
    assert [result["structuredContent"]["result"] for result in results] == [1, 2, 3]
    assert results[0]["content"] == [{"type": "text", "text": "1"}]


async def test_m3_failures_are_results_not_exceptions(tools: dict[str, BaseTool]) -> None:
    for result in (await _call(tools["fail"], reason="x"), await _call(tools["add"], a="x")):
        assert result["isError"] is True and result["content"][0]["text"]


async def test_m4_litellm_sends_a_json_schema_declaration() -> None:
    sent: list[Any] = []

    class Client(LiteLLMClient):
        async def acompletion(self, **kwargs: Any) -> Any:
            sent.append(kwargs["tools"])
            raise ConnectionError("stop here")

    schema = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    declaration = types.FunctionDeclaration(
        name="find", description="Find.", parameters_json_schema=schema
    )
    request = LlmRequest(
        contents=[types.Content(role="user", parts=[types.Part(text="x")])],
        config=types.GenerateContentConfig(tools=[types.Tool(function_declarations=[declaration])]),
    )
    model = LiteLlm(model="openai/test", llm_client=Client())
    with pytest.raises(ConnectionError):
        async for _ in model.generate_content_async(request):
            pass
    ((tool,),) = sent
    assert tool["function"]["name"] == "find"
    assert tool["function"]["parameters"]["properties"] == {"q": {"type": "string"}}
