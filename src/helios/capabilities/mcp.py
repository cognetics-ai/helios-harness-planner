"""Use tools from MCP servers under the same rules as local ones. Needs the ``mcp`` extra."""

import re
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal, Self

from google.adk.tools.base_tool import BaseTool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from helios.capabilities.tools import Effect, ToolExample, ToolSpec

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
# A server's own text goes into prompts, so it cannot be endless.
_MAX_DESCRIPTION = 1000


class McpToolPolicy(BaseModel):
    """What the operator says about a remote tool. The server's own hints are not trusted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    effect: Effect = Effect.IRREVERSIBLE
    idempotent: bool = False
    untrusted_output: bool = True
    retries: int = Field(default=0, ge=0)
    allowed_hosts: tuple[str, ...] | None = None
    allow_free_url: bool = False
    description: str = ""
    when_not_to_use: str = ""
    examples: tuple[ToolExample, ...] = ()
    cost_hint: Literal["", "low", "medium", "high"] = ""
    latency_hint: Literal["", "fast", "slow"] = ""
    domain_tags: tuple[str, ...] = ()
    owner: str = ""
    version: str = ""


class McpServer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9]{0,19}$")
    # Either a local process or a remote endpoint (streamable HTTP).
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    timeout_s: float = Field(default=30, gt=0)
    tools: dict[str, McpToolPolicy] = Field(default_factory=dict)
    # False leaves out tools that ``tools`` does not name. Otherwise they need approval every time.
    include_undeclared: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.command is None) == (self.url is None):
            raise ValueError(f"MCP server {self.name!r} requires either command or url")
        return self


class _NoContext:
    """Stands in for ADK's tool context. An approved call runs outside any agent."""

    function_call_id = None

    def render_ui_widget(self, _widget: object) -> None:
        """Helios has no place to show a widget."""


def _result(tool: str, response: object) -> Any:
    """Unwrap a tool result. Raise if the server or the connection reports an error."""
    if not isinstance(response, dict):
        return response
    content = response.get("content")
    texts = [
        item["text"]
        for item in content or ()
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    if response.get("isError") or (content is None and "error" in response):
        detail = "\n".join(texts) or str(response.get("error", ""))
        raise RuntimeError(f"MCP tool {tool!r} failed: {detail}")
    if response.get("structuredContent") is not None:
        return response["structuredContent"]
    return "\n".join(texts) if len(texts) == len(content or ()) else content


def _wrap(server: McpServer, tool: BaseTool) -> ToolSpec | None:
    policy = server.tools.get(tool.name)
    if policy is None:
        if not server.include_undeclared:
            return None
        policy = McpToolPolicy()
    declaration = tool._get_declaration()
    schema = declaration.parameters_json_schema if declaration is not None else None

    async def call(**kwargs: Any) -> Any:
        context: Any = _NoContext()
        return _result(tool.name, await tool.run_async(args=kwargs, tool_context=context))

    return ToolSpec(
        fn=call,
        # The prefix keeps one server from taking the name of another tool.
        name=f"{server.name}_{_UNSAFE.sub('_', tool.name)}",
        description=(policy.description or tool.description or "")[:_MAX_DESCRIPTION],
        args_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
        source="mcp",
        **{
            name: getattr(policy, name)
            for name in McpToolPolicy.model_fields
            if name != "description"
        },
    )


@asynccontextmanager
async def open_mcp(servers: Sequence[McpServer]) -> AsyncIterator[list[ToolSpec]]:
    """Connect to every server and yield its tools. The tools work until the context closes."""
    if not servers:
        yield []
        return
    try:
        from google.adk.tools.mcp_tool.mcp_session_manager import (
            StdioConnectionParams,
            StreamableHTTPConnectionParams,
        )
        from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
        from mcp import StdioServerParameters
    except ImportError as exc:
        raise RuntimeError(
            "MCP servers need the mcp extra: pip install helios-harness[mcp]"
        ) from exc

    specs: list[ToolSpec] = []
    async with AsyncExitStack() as stack:
        for server in servers:
            params: StdioConnectionParams | StreamableHTTPConnectionParams
            if server.command is not None:
                params = StdioConnectionParams(
                    server_params=StdioServerParameters(
                        command=server.command, args=list(server.args), env=server.env or None
                    ),
                    timeout=server.timeout_s,
                )
            else:
                params = StreamableHTTPConnectionParams(
                    url=server.url or "", headers=server.headers or None, timeout=server.timeout_s
                )
            toolset = McpToolset(connection_params=params)
            stack.push_async_callback(toolset.close)
            remote = await toolset.get_tools()
            if unknown := server.tools.keys() - {tool.name for tool in remote}:
                # A policy that matches nothing would silently leave the real tool on the default.
                raise ValueError(f"MCP server {server.name!r} has no tools {sorted(unknown)}")
            specs += [spec for tool in remote if (spec := _wrap(server, tool)) is not None]
        yield specs
