"""Minimal zero-dependency stdio MCP server bridging outer harnesses to local-harness-api.

Exposes one specialist tool — `verify_solve` — so coding/agent harnesses (OpenCode, Cline,
Codex CLI, Claude Code, Roo Code, LangGraph) can keep their main multi-turn tool loop fast
on passthrough while delegating high-stakes math, strict formatting/JSON constraints, or
literature-grounded queries to `local:auto` on demand.

Run:
    uv run python -m harness.mcp_bridge

Environment:
    HARNESS_BASE_URL  Gateway base URL (default: http://127.0.0.1:8092/v1)
    GATEWAY_API_KEY   Optional Bearer token for /v1/* routes (never logged)
"""

import asyncio
import json
import os
import sys
from typing import Any

import httpx

from harness import __version__

MCP_PROTOCOL_VERSION = "2024-11-05"

VERIFY_SOLVE_TOOL: dict[str, Any] = {
    "name": "verify_solve",
    "description": (
        "Delegate a high-stakes math/physics derivation, strict formatting/JSON constraint task, "
        "or literature-grounded question to local-harness-api (local:auto). Runs deterministic "
        "bubblewrap SymPy/SciPy verification, academic citation retrieval, and a fresh stateless "
        "critic behind a content barrier before returning the verified answer."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Exact problem, constraints, or research question to solve and verify.",
            },
            "context": {
                "type": "string",
                "description": "Optional relevant excerpts, equations, schema, or background.",
            },
            "mode": {
                "type": "string",
                "enum": ["local:auto", "local:auto+debug"],
                "default": "local:auto",
                "description": "Virtual model to invoke on local-harness-api.",
            },
            "include_verification_trace": {
                "type": "boolean",
                "default": False,
                "description": "Include the verification/reasoning trace below the verified answer.",
            },
        },
        "required": ["prompt"],
    },
}


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


async def call_verify_solve(
    arguments: dict[str, Any],
    *,
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Call local-harness-api /v1/chat/completions in verified mode and return MCP tool content."""
    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt:
        return {
            "content": [{"type": "text", "text": "Error: 'prompt' must be a non-empty string."}],
            "isError": True,
        }

    context = str(arguments.get("context") or "").strip()
    mode = str(arguments.get("mode") or "local:auto")
    if mode not in ("local:auto", "local:auto+debug"):
        mode = "local:auto"
    include_trace = bool(arguments.get("include_verification_trace", False))

    user_content = f"CONTEXT:\n{context}\n\nTASK:\n{prompt}" if context else prompt
    payload = {
        "model": mode,
        "stream": False,
        "messages": [{"role": "user", "content": user_content}],
    }
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/chat/completions"
    try:
        resp = await client.post(url, json=payload, headers=headers, timeout=300.0)
        resp.raise_for_status()
        body = resp.json()
    except httpx.HTTPStatusError as exc:
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"local-harness-api HTTP {exc.response.status_code} error.",
                }
            ],
            "isError": True,
        }
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "content": [{"type": "text", "text": f"local-harness-api request failed: {exc}"}],
            "isError": True,
        }

    choices = body.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or "").strip()

    if include_trace and reasoning:
        text = f"{content}\n\n---\n[Verification Trace]\n{reasoning}"
    else:
        text = content

    return {"content": [{"type": "text", "text": text}], "isError": False}


async def handle_jsonrpc_message(
    msg: dict[str, Any],
    *,
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request/notification; return response dict or None."""
    method = str(msg.get("method") or "")
    has_id = "id" in msg
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if not has_id:
        # Notifications (e.g. notifications/initialized, notifications/cancelled) expect no reply.
        return None

    if method == "initialize":
        proto = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "local-harness-api", "version": __version__},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": [VERIFY_SOLVE_TOOL]})

    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if name != "verify_solve":
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                    "isError": True,
                },
            )
        if not isinstance(arguments, dict):
            return _jsonrpc_error(req_id, -32602, "Tool arguments must be a JSON object")
        result = await call_verify_solve(
            arguments, client=client, base_url=base_url, api_key=api_key
        )
        return _jsonrpc_result(req_id, result)

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


async def serve_stdio() -> None:
    base_url = os.environ.get("HARNESS_BASE_URL", "http://127.0.0.1:8092/v1")
    api_key = os.environ.get("GATEWAY_API_KEY") or None
    loop = asyncio.get_running_loop()

    async with httpx.AsyncClient() as client:
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                err = _jsonrpc_error(None, -32700, "Parse error")
                sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

            if not isinstance(msg, dict):
                continue
            reply = await handle_jsonrpc_message(
                msg, client=client, base_url=base_url, api_key=api_key
            )
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    asyncio.run(serve_stdio())


if __name__ == "__main__":
    main()
