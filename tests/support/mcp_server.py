"""A small MCP server for tests. Runs as a child process and talks over its standard streams."""

import os
import sys
from importlib import import_module
from typing import Any


def _server() -> Any:
    try:
        return import_module("mcp.server.fastmcp").FastMCP("demo")
    except ImportError:
        return import_module("mcp.server").MCPServer("demo")


server = _server()


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@server.tool()
def fail(reason: str) -> str:
    """Always fail."""
    raise ValueError(reason)


@server.tool()
def append(path: str, line: str) -> str:
    """Append a line to a file."""
    with open(path, "a") as file:
        file.write(line + "\n")
    return f"appended for {os.environ.get('DEMO_USER')}"


if __name__ == "__main__":
    sys.stderr = open(os.devnull, "w")
    server.run()
