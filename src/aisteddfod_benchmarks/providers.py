from __future__ import annotations

import http.client
import json
import random
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import ModelConfig

_SSL_CONTEXT = ssl.create_default_context()
_THREAD_CONNECTIONS = threading.local()
_STALE_SOCKET_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    BrokenPipeError,
    ConnectionResetError,
)


@dataclass
class ProviderResponse:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    latency_ms: int
    stop_reason: str | None
    raw: dict[str, Any]


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _connection_pool() -> dict[tuple[str, str, int, int], http.client.HTTPConnection]:
    pool = getattr(_THREAD_CONNECTIONS, "pool", None)
    if pool is None:
        pool = {}
        _THREAD_CONNECTIONS.pool = pool
    return pool


def _drop_connection(key: tuple[str, str, int, int]) -> None:
    conn = _connection_pool().pop(key, None)
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass


def close_connections() -> None:
    pool = getattr(_THREAD_CONNECTIONS, "pool", None)
    if not pool:
        return
    for conn in list(pool.values()):
        try:
            conn.close()
        except OSError:
            pass
    pool.clear()


def _send_pooled(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout: int,
) -> tuple[int, Any, bytes]:
    parsed = urllib.parse.urlsplit(url)
    scheme, host = parsed.scheme.lower(), parsed.hostname or ""
    if (
        scheme not in {"http", "https"}
        or not host
        or (scheme in urllib.request.getproxies() and not urllib.request.proxy_bypass(host))
    ):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return getattr(response, "status", 200), getattr(response, "headers", {}), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()

    port = parsed.port or (443 if scheme == "https" else 80)
    target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    key = (scheme, host, port, timeout)
    pool = _connection_pool()

    for _ in range(2):
        conn = pool.get(key)
        reused = conn is not None
        if conn is None:
            conn = (
                http.client.HTTPSConnection(host, port, timeout=timeout, context=_SSL_CONTEXT)
                if scheme == "https"
                else http.client.HTTPConnection(host, port, timeout=timeout)
            )
            pool[key] = conn
        try:
            conn.request("POST", target, body=body, headers=headers)
            response = conn.getresponse()
            raw_body = response.read()
        except _STALE_SOCKET_ERRORS:
            _drop_connection(key)
            if reused:
                continue
            raise
        except Exception:
            _drop_connection(key)
            raise
        if response.will_close:
            _drop_connection(key)
        return response.status, response.headers, raw_body
    raise AssertionError("unreachable")


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    attempts: int = 5,
    timeout: int = 180,
) -> tuple[dict[str, Any], int]:
    # Identify the client instead of urllib's default Python user agent, which
    # some Cloudflare-protected inference proxies reject (see issue #3).
    headers = dict(headers)
    if not any(name.lower() == "user-agent" for name in headers):
        headers["User-Agent"] = "cymraeg-bench (+https://github.com/BangorAI/cymraeg-bench)"
    if not any(name.lower() == "connection" for name in headers):
        headers["Connection"] = "keep-alive"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    retryable = {408, 409, 429, 500, 502, 503, 504}
    for attempt in range(attempts):
        started = time.monotonic()
        try:
            status, resp_headers, raw_body = _send_pooled(url, headers, body, timeout)
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:
            if attempt == attempts - 1:
                raise ProviderError(f"Gwall rhwydwaith: {exc}") from exc
            delay = 2**attempt
        else:
            if 200 <= status < 300:
                parsed = json.loads(raw_body.decode("utf-8"))
                return parsed, round((time.monotonic() - started) * 1000)
            detail = raw_body.decode("utf-8", errors="replace")[:1000]
            if status not in retryable or attempt == attempts - 1:
                raise ProviderError(f"HTTP {status}: {detail}", status)
            retry_after = resp_headers.get("Retry-After") if hasattr(resp_headers, "get") else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
        time.sleep(min(60.0, delay + random.random() * 0.25))
    raise AssertionError("unreachable")


def _estimated_cost(model: ModelConfig, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if (
        input_tokens is None
        or output_tokens is None
        or model.input_usd_per_million is None
        or model.output_usd_per_million is None
    ):
        return None
    return (
        input_tokens * model.input_usd_per_million
        + output_tokens * model.output_usd_per_million
    ) / 1_000_000


def _require_key(model: ModelConfig) -> str:
    key = model.api_key
    if key:
        return key
    if model.provider == "openai_compatible":
        return "not-required"
    raise ProviderError(f"Mae {model.api_key_env} ar goll ar gyfer {model.label}")


def generate(
    model: ModelConfig,
    system: str,
    user: str,
    *,
    max_tokens: int,
) -> ProviderResponse:
    key = _require_key(model)
    effective_max_tokens = max(max_tokens, model.min_output_tokens or 0)
    if model.provider == "openai":
        response = _openai(model, key, system, user, effective_max_tokens)
    elif model.provider == "anthropic":
        response = _anthropic(model, key, system, user, effective_max_tokens)
    elif model.provider == "openrouter":
        response = _chat(model, key, system, user, effective_max_tokens, openrouter=True)
    elif model.provider == "openai_compatible":
        response = _chat(model, key, system, user, effective_max_tokens, openrouter=False)
    else:
        raise ProviderError(f"Darparwr anhysbys: {model.provider}")
    if response.stop_reason in {"length", "max_tokens", "incomplete"}:
        raise ProviderError(
            f"Ateb wedi'i dorri gan y terfyn tocynnau ({response.stop_reason})"
        )
    if response.stop_reason != "refusal" and not response.text.strip():
        raise ProviderError("Ateb gwag gan y darparwr")
    return response


def _openai(model: ModelConfig, key: str, system: str, user: str, max_tokens: int) -> ProviderResponse:
    payload: dict[str, Any] = {
        "model": model.api_model,
        "input": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        # The Responses API rejects values below 16, even for one-token
        # classification suites.
        "max_output_tokens": max(16, max_tokens),
        "store": False,
    }
    if model.reasoning_effort:
        payload["reasoning"] = {"effort": model.reasoning_effort}
    raw, latency = _post_json(
        f"{model.resolved_base_url}/responses",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        payload,
    )
    text = raw.get("output_text", "")
    refused = False
    if not text:
        parts: list[str] = []
        for item in raw.get("output", []):
            for block in item.get("content", []):
                if block.get("type") in {"output_text", "text"}:
                    parts.append(block.get("text", ""))
                elif block.get("type") == "refusal":
                    refused = True
                    parts.append(block.get("refusal", ""))
        text = "".join(parts)
    usage = raw.get("usage", {})
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return ProviderResponse(
        text=text,
        model=raw.get("model", model.api_model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=_estimated_cost(model, input_tokens, output_tokens),
        latency_ms=latency,
        stop_reason="refusal" if refused else raw.get("status"),
        raw=raw,
    )


def _anthropic(model: ModelConfig, key: str, system: str, user: str, max_tokens: int) -> ProviderResponse:
    payload: dict[str, Any] = {
        "model": model.api_model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
    }
    if model.reasoning_effort:
        payload["output_config"] = {"effort": model.reasoning_effort}
    raw, latency = _post_json(
        f"{model.resolved_base_url}/messages",
        {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        payload,
    )
    text = "".join(block.get("text", "") for block in raw.get("content", []) if block.get("type") == "text")
    usage = raw.get("usage", {})
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return ProviderResponse(
        text=text,
        model=raw.get("model", model.api_model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=_estimated_cost(model, input_tokens, output_tokens),
        latency_ms=latency,
        stop_reason=raw.get("stop_reason"),
        raw=raw,
    )


def _chat(
    model: ModelConfig,
    key: str,
    system: str,
    user: str,
    max_tokens: int,
    *,
    openrouter: bool,
) -> ProviderResponse:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": model.api_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if model.supports_seed:
        payload["seed"] = 1
    if model.repetition_penalty is not None:
        payload["repetition_penalty"] = model.repetition_penalty
    if openrouter:
        headers.update(
            {
                "HTTP-Referer": "https://aisteddfod.com",
                "X-Title": "AIsteddfod Welsh Benchmarks",
                "X-OpenRouter-Metadata": "enabled",
            }
        )
        payload["provider"] = {"require_parameters": True}
        if model.reasoning_effort:
            payload["reasoning"] = {
                "effort": model.reasoning_effort,
                "exclude": True,
            }
    raw, latency = _post_json(
        f"{model.resolved_base_url}/chat/completions", headers, payload
    )
    choice = raw.get("choices", [{}])[0]
    content = choice.get("message", {}).get("content", "")
    if isinstance(content, list):
        text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    else:
        text = str(content or "")
    usage = raw.get("usage", {})
    input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
    output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
    cost = usage.get("cost")
    if cost is None:
        cost = _estimated_cost(model, input_tokens, output_tokens)
    return ProviderResponse(
        text=text,
        model=raw.get("model", model.api_model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=float(cost) if cost is not None else None,
        latency_ms=latency,
        stop_reason=choice.get("finish_reason"),
        raw=raw,
    )
