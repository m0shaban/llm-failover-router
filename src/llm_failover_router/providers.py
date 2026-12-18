"""HTTP provider adapters for OpenAI-compatible, DeepSeek, Ollama, Anthropic, and Gemini."""

from __future__ import annotations

from typing import Any

import requests

from .models import ProviderCallError, ProviderConfig

_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})


def _post_json(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: float,
) -> dict[str, Any]:
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)
    except requests.Timeout as exc:
        raise ProviderCallError(f"Request timed out after {timeout_seconds}s: {exc}", retryable=True) from exc
    except requests.RequestException as exc:
        raise ProviderCallError(f"Network error: {exc}", retryable=True) from exc

    status = response.status_code
    if status >= 400:
        retryable = status not in _NON_RETRYABLE_STATUS_CODES
        body_preview = (response.text or "")[:200]
        raise ProviderCallError(
            f"HTTP {status}: {body_preview}",
            status_code=status,
            retryable=retryable,
        )

    try:
        data: dict[str, Any] = response.json()
    except ValueError as exc:
        raise ProviderCallError(f"Invalid JSON response: {exc}", status_code=status, retryable=True) from exc
    return data


def _extract_usage(raw: dict[str, Any]) -> dict[str, int]:
    usage = raw.get("usage")
    if isinstance(usage, dict):
        out: dict[str, int] = {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"):
            val = usage.get(k)
            if isinstance(val, int):
                out[k] = val
        return out
    meta = raw.get("usageMetadata")
    if isinstance(meta, dict):
        out = {}
        if isinstance(meta.get("promptTokenCount"), int):
            out["prompt_tokens"] = meta["promptTokenCount"]
        if isinstance(meta.get("candidatesTokenCount"), int):
            out["completion_tokens"] = meta["candidatesTokenCount"]
        if isinstance(meta.get("totalTokenCount"), int):
            out["total_tokens"] = meta["totalTokenCount"]
        return out
    return {}


def call_provider(
    provider: ProviderConfig,
    messages: list[dict[str, str]],
    *,
    timeout_seconds: float,
    temperature: float | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> tuple[str, str, dict[str, int], dict[str, Any]]:
    """Invoke a single LLM provider and return `(content, model_used, usage, raw_json)`."""
    ptype = provider.resolved_type()
    base_headers: dict[str, str] = {"Content-Type": "application/json", **provider.extra_headers}

    if ptype in ("openai", "deepseek", "openai_compatible"):
        default_url = (
            "https://api.deepseek.com/v1/chat/completions"
            if ptype == "deepseek"
            else "https://api.openai.com/v1/chat/completions"
        )
        url = provider.endpoint or default_url
        model = provider.model or ("deepseek-chat" if ptype == "deepseek" else "gpt-4o-mini")
        headers = {**base_headers}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        payload: dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        raw = _post_json(url, payload=payload, headers=headers, timeout_seconds=timeout_seconds)
        try:
            content = str(raw["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderCallError(f"Malformed OpenAI-compatible payload: {exc}", retryable=True) from exc
        return content, model, _extract_usage(raw), raw

    if ptype == "ollama":
        model = provider.model or "llama3"
        endpoint = (provider.endpoint or "http://localhost:11434/api/chat").rstrip("/")
        use_generate = endpoint.endswith("/api/generate")
        if not use_generate and not endpoint.endswith("/api/chat"):
            endpoint = f"{endpoint}/api/chat"

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        if use_generate:
            combined_prompt = "\n".join(m["content"] for m in messages)
            payload = {"model": model, "prompt": combined_prompt, "stream": False}
        else:
            payload = {"model": model, "messages": messages, "stream": False}
        if options:
            payload["options"] = options
        if json_mode:
            payload["format"] = "json"

        raw = _post_json(endpoint, payload=payload, headers=base_headers, timeout_seconds=timeout_seconds)
        if use_generate:
            content = str(raw.get("response", ""))
        else:
            msg = raw.get("message")
            content = str(msg.get("content", "")) if isinstance(msg, dict) else str(raw.get("response", ""))
        usage: dict[str, int] = {}
        if isinstance(raw.get("prompt_eval_count"), int):
            usage["prompt_tokens"] = raw["prompt_eval_count"]
        if isinstance(raw.get("eval_count"), int):
            usage["completion_tokens"] = raw["eval_count"]
        return content, model, usage, raw

    if ptype == "anthropic":
        model = provider.model or "claude-3-5-sonnet-latest"
        url = provider.endpoint or "https://api.anthropic.com/v1/messages"
        headers = {
            **base_headers,
            "x-api-key": provider.api_key,
            "anthropic-version": "2023-06-01",
        }
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") != "system"
        ]
        payload = {
            "model": model,
            "max_tokens": max_tokens or 1024,
            "messages": chat_msgs,
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)
        if temperature is not None:
            payload["temperature"] = temperature

        raw = _post_json(url, payload=payload, headers=headers, timeout_seconds=timeout_seconds)
        try:
            blocks = raw["content"]
            content = "".join(
                str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderCallError(f"Malformed Anthropic payload: {exc}", retryable=True) from exc
        return content, model, _extract_usage(raw), raw

    if ptype == "gemini":
        model = provider.model or "gemini-2.0-flash"
        url = (
            provider.endpoint
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        headers = {**base_headers}
        if provider.api_key:
            headers["x-goog-api-key"] = provider.api_key

        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        payload = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        gen_cfg: dict[str, Any] = {}
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        raw = _post_json(url, payload=payload, headers=headers, timeout_seconds=timeout_seconds)
        try:
            parts = raw["candidates"][0]["content"]["parts"]
            content = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderCallError(f"Malformed Gemini payload: {exc}", retryable=True) from exc
        return content, model, _extract_usage(raw), raw

    raise ProviderCallError(f"Unsupported provider: {provider.name!r}", retryable=False)
