"""Zero-dependency Model Context Protocol (MCP) stdio server for llm-failover-router.

Configures providers from environment variables:
- `LLM_ROUTER_PROVIDERS`: optional JSON array of ProviderConfig dicts.
- Otherwise auto-discovers from: `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GEMINI_API_KEY`, and local Ollama (`OLLAMA_MODEL` or `LLM_ROUTER_ENABLE_OLLAMA=1`).

Run directly:
    llm-failover-router-mcp
    python -m llm_failover_router.mcp_server
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from . import __version__
from .models import ProviderConfig
from .router import LLMRouter

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "llm_generate",
        "description": "Generate text across configured LLM providers with Circuit Breaker & smart HTTP failover.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "system_prompt": {"type": "string"},
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer"},
                "json_mode": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "llm_chat",
        "description": "Send a multi-turn chat message array across configured LLM providers with automatic failover.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["role", "content"],
                    },
                },
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer"},
                "json_mode": {"type": "boolean", "default": False},
            },
            "required": ["messages"],
        },
    },
    {
        "name": "router_health",
        "description": "Return configured providers and live Circuit Breaker states (closed/open/half_open).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

_ROUTER: LLMRouter | None = None


def build_router_from_env() -> LLMRouter:
    """Construct an `LLMRouter` instance from process environment variables."""
    raw_json = os.environ.get("LLM_ROUTER_PROVIDERS", "").strip()
    providers: list[ProviderConfig] = []

    if raw_json:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, list):
            raise ValueError("LLM_ROUTER_PROVIDERS must be a JSON array.")
        for item in parsed:
            if not isinstance(item, dict) or "name" not in item:
                raise ValueError("Each provider entry must be a JSON object with 'name'.")
            providers.append(
                ProviderConfig(
                    name=str(item["name"]),
                    api_key=str(item.get("api_key", "")),
                    model=str(item.get("model", "")),
                    endpoint=str(item.get("endpoint", "")),
                    provider_type=item.get("provider_type", "auto"),
                    timeout_seconds=item.get("timeout_seconds"),
                    max_retries=item.get("max_retries"),
                )
            )
    else:
        if os.environ.get("DEEPSEEK_API_KEY"):
            providers.append(
                ProviderConfig(
                    name="deepseek",
                    api_key=os.environ["DEEPSEEK_API_KEY"],
                    model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                )
            )
        if os.environ.get("OPENAI_API_KEY"):
            providers.append(
                ProviderConfig(
                    name="openai",
                    api_key=os.environ["OPENAI_API_KEY"],
                    model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                )
            )
        if os.environ.get("ANTHROPIC_API_KEY"):
            providers.append(
                ProviderConfig(
                    name="anthropic",
                    api_key=os.environ["ANTHROPIC_API_KEY"],
                    model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
                )
            )
        if os.environ.get("GEMINI_API_KEY"):
            providers.append(
                ProviderConfig(
                    name="gemini",
                    api_key=os.environ["GEMINI_API_KEY"],
                    model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
                )
            )
        if os.environ.get("OLLAMA_MODEL") or os.environ.get("LLM_ROUTER_ENABLE_OLLAMA") == "1":
            providers.append(
                ProviderConfig(
                    name="ollama-local",
                    provider_type="ollama",
                    endpoint=os.environ.get("OLLAMA_ENDPOINT", "http://localhost:11434"),
                    model=os.environ.get("OLLAMA_MODEL", "llama3"),
                )
            )

    if not providers:
        raise ValueError(
            "No LLM providers configured. Set one of DEEPSEEK_API_KEY, OPENAI_API_KEY, "
            "ANTHROPIC_API_KEY, GEMINI_API_KEY, LLM_ROUTER_ENABLE_OLLAMA=1, or LLM_ROUTER_PROVIDERS."
        )

    return LLMRouter(
        providers=providers,
        timeout_seconds=float(os.environ.get("LLM_ROUTER_TIMEOUT", "15")),
        max_retries=int(os.environ.get("LLM_ROUTER_MAX_RETRIES", "1")),
        failure_threshold=int(os.environ.get("LLM_ROUTER_FAILURE_THRESHOLD", "3")),
        cooldown_seconds=float(os.environ.get("LLM_ROUTER_COOLDOWN", "30")),
    )


def _get_router() -> LLMRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = build_router_from_env()
    return _ROUTER


def _call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    router = _get_router()

    if name == "router_health":
        return {
            "providers": [p.name for p in router.providers],
            "health": router.get_health(),
        }

    if name == "llm_generate":
        resp = router.generate(
            str(arguments["prompt"]),
            system_prompt=arguments.get("system_prompt"),
            temperature=arguments.get("temperature"),
            max_tokens=arguments.get("max_tokens"),
            json_mode=bool(arguments.get("json_mode", False)),
        )
        return {
            "content": resp.content,
            "provider_used": resp.provider_used,
            "model_used": resp.model_used,
            "latency_ms": resp.latency_ms,
            "usage": resp.usage,
            "errors": resp.errors,
        }

    if name == "llm_chat":
        resp = router.chat(
            arguments["messages"],
            temperature=arguments.get("temperature"),
            max_tokens=arguments.get("max_tokens"),
            json_mode=bool(arguments.get("json_mode", False)),
        )
        return {
            "content": resp.content,
            "provider_used": resp.provider_used,
            "model_used": resp.model_used,
            "latency_ms": resp.latency_ms,
            "usage": resp.usage,
            "errors": resp.errors,
        }

    raise ValueError(f"Unknown tool: {name!r}")


def handle_jsonrpc_message(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}

    if msg_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "llm-failover-router", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = params.get("arguments") or {}
        try:
            payload = _call_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            stdout.flush()
            continue

        response = handle_jsonrpc_message(request)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    serve_stdio()


if __name__ == "__main__":
    main()
