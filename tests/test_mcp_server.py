"""End-to-end stdio JSON-RPC 2.0 MCP server tests for llm-failover-router."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

from llm_failover_router import mcp_server


def test_mcp_stdio_initialize_list_and_health() -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "router_health", "arguments": {}}},
    ]
    env = {**os.environ, "LLM_ROUTER_ENABLE_OLLAMA": "1"}
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "llm_failover_router.mcp_server"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
        timeout=20,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(responses) == 3
    assert responses[0]["result"]["serverInfo"]["name"] == "llm-failover-router"
    assert {t["name"] for t in responses[1]["result"]["tools"]} == {
        "llm_generate",
        "llm_chat",
        "router_health",
    }

    health_data = json.loads(responses[2]["result"]["content"][0]["text"])
    assert "ollama-local" in health_data["providers"]
    assert health_data["health"]["ollama-local"]["state"] == "closed"


def test_mcp_llm_generate_tool_mocked(monkeypatch: object) -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = ""
    mock_resp.json.return_value = {"message": {"content": "Hello via MCP"}, "eval_count": 4}

    mcp_server._ROUTER = None
    with patch.dict(os.environ, {"LLM_ROUTER_ENABLE_OLLAMA": "1"}, clear=False), patch(
        "requests.post", return_value=mock_resp
    ):
        reply = mcp_server.handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "llm_generate", "arguments": {"prompt": "ping"}},
            }
        )
    mcp_server._ROUTER = None
    assert reply is not None
    data = json.loads(reply["result"]["content"][0]["text"])
    assert data["content"] == "Hello via MCP"
    assert data["provider_used"] == "ollama-local"
