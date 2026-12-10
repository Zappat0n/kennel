#!/usr/bin/env python3
"""A minimal stdio MCP server for kennel's tests. Stdlib only.

Speaks newline-delimited JSON-RPC 2.0, the same framing the real
`@modelcontextprotocol/server-everything` uses: one JSON object per line, no
`Content-Length` header. Implements `initialize`,
`notifications/initialized`, `tools/list` and `tools/call`.

Environment:
  KENNEL_MCP_PID_FILE               written with this process's PID at startup
  KENNEL_MCP_STUB_DELAY_MS          sleep this long before answering a request
  KENNEL_MCP_STUB_EXIT_AFTER_LIST   exit once `tools/list` has been answered

The `inputSchema` of both tools carries `x-kennel-passthrough`, a key no
`schemars` derive would ever emit, so a test can prove the schema is forwarded
unmodified rather than rebuilt from a Rust type.
"""

import json
import os
import signal
import sys
import time

PID_FILE_ENV = "KENNEL_MCP_PID_FILE"
DELAY_ENV = "KENNEL_MCP_STUB_DELAY_MS"
EXIT_AFTER_LIST_ENV = "KENNEL_MCP_STUB_EXIT_AFTER_LIST"

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the input",
        "inputSchema": {
            "type": "object",
            "x-kennel-passthrough": {"kept": True},
            "properties": {"message": {"type": "string", "maxLength": 100}},
            "required": ["message"],
        },
    },
    {
        "name": "add",
        "description": "Add two numbers",
        "inputSchema": {
            "type": "object",
            "x-kennel-passthrough": {"kept": True},
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
    },
]


def write(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def result(request_id, payload):
    write({"jsonrpc": "2.0", "id": request_id, "result": payload})


def failed(request_id, code, message):
    write(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
    )


def call_tool(request_id, params):
    name = params.get("name")
    arguments = params.get("arguments") or {}

    if name == "echo":
        result(
            request_id,
            {"content": [{"type": "text", "text": "Echo: " + str(arguments.get("message", ""))}]},
        )
    elif name == "add":
        total = int(arguments.get("a", 0)) + int(arguments.get("b", 0))
        result(request_id, {"content": [{"type": "text", "text": str(total)}]})
    else:
        result(
            request_id,
            {
                "content": [{"type": "text", "text": "unknown tool %s" % name}],
                "isError": True,
            },
        )


def main():
    pid_file = os.environ.get(PID_FILE_ENV)
    if pid_file:
        with open(pid_file, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    delay = int(os.environ.get(DELAY_ENV, "0")) / 1000.0
    exit_after_list = bool(os.environ.get(EXIT_AFTER_LIST_ENV))

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = message.get("method")
        request_id = message.get("id")

        if delay:
            time.sleep(delay)

        if method == "initialize":
            params = message.get("params") or {}
            result(
                request_id,
                {
                    "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "stub", "version": "0"},
                },
            )
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            result(request_id, {"tools": TOOLS})
            if exit_after_list:
                return
        elif method == "tools/call":
            call_tool(request_id, message.get("params") or {})
        elif request_id is not None:
            failed(request_id, -32601, "method not found: %s" % method)


if __name__ == "__main__":
    main()
