"""Thin wrapper over Groq (primary) + Gemini (fallback) OpenAI-compatible APIs.

Keeps the exact same CallGuard, cost accounting, JSONL logging, and CallResult
contract expected by pipeline.py, generate.py, and the FastAPI app.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from queryguard.config import load_env, log_target

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_REQUESTS = 50
MAX_CALLS_PER_QUESTION = 4
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

_RETRYABLE_STATUSES = (429, 500, 502, 503, 504)


@dataclass(frozen=True)
class ModelPricing:
    """USD per million tokens (kept minimal for ledger compatibility)."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float


PRICING: dict[str, ModelPricing] = {
    "openai/gpt-oss-20b": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "openai/gpt-oss-120b": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "gemini-3.8-flash": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "gemini-3.5-flash-lite": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "gemini-helium": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "claude-sonnet-5": ModelPricing(input_usd_per_mtok=2.00, output_usd_per_mtok=10.00),
    "claude-haiku-4-5": ModelPricing(input_usd_per_mtok=1.00, output_usd_per_mtok=5.00),
}


def sdk_error_types() -> tuple[type[BaseException], ...]:
    """Return error types that callers may classify as API errors."""
    return (urllib.error.URLError, urllib.error.HTTPError, TimeoutError)


def is_auth_failure(exc: BaseException | None) -> bool:
    """True when the provider rejected the key or is temporarily unavailable/rate-limited."""
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 429, 500, 502, 503, 504):
        return True
    if isinstance(exc, (urllib.error.URLError, TimeoutError)):
        return True
    sdk = sys.modules.get("anthropic")
    return sdk is not None and isinstance(exc, (sdk.AuthenticationError, sdk.PermissionDeniedError))


class RequestCapExceeded(RuntimeError):
    """The process-wide request cap was hit. No API call was made."""


_request_count = 0


def request_count() -> int:
    return _request_count


def reset_request_count() -> None:
    global _request_count
    _request_count = 0


def max_requests() -> int:
    raw = os.getenv("QUERYGUARD_MAX_REQUESTS")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_REQUESTS
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"QUERYGUARD_MAX_REQUESTS is not an integer: {raw!r}") from exc


def log_path() -> Path:
    return log_target("QUERYGUARD_LLM_LOG", "llm_calls.jsonl", on_platform="off")


class CallGuard:
    def before_call(self) -> None:
        global _request_count
        cap = max_requests()
        if _request_count >= cap:
            raise RequestCapExceeded(
                f"request cap of {cap} reached ({_request_count} made); "
                "raise QUERYGUARD_MAX_REQUESTS if this is intentional"
            )
        _request_count += 1

    def after_call(self, entry: dict[str, Any], log: Path | None = None) -> None:
        append_log(entry, log)


PROCESS_GUARD = CallGuard()


class DemoCallGuard(CallGuard):
    def __init__(self, log: Path | None = None) -> None:
        self._log = log

    def before_call(self) -> None:
        pass

    def after_call(self, entry: dict[str, Any], log: Path | None = None) -> None:
        if self._log is not None:
            append_log(entry, self._log)


def _usage_field(usage: Any, name: str) -> int:
    return int(getattr(usage, name, None) or 0)


def estimate_cost_usd(model: str, usage: Any) -> float:
    pricing = PRICING.get(model)
    if pricing is None:
        return 0.0
    per_input_token = pricing.input_usd_per_mtok / 1_000_000
    per_output_token = pricing.output_usd_per_mtok / 1_000_000
    return (
        _usage_field(usage, "input_tokens") * per_input_token
        + _usage_field(usage, "cache_creation_input_tokens") * per_input_token * CACHE_WRITE_MULTIPLIER
        + _usage_field(usage, "cache_read_input_tokens") * per_input_token * CACHE_READ_MULTIPLIER
        + _usage_field(usage, "output_tokens") * per_output_token
    )


def upper_bound_cost_usd(model: str, system_blocks: Any, user_message: str, max_tokens: int) -> float:
    pricing = PRICING.get(model)
    if pricing is None:
        return 0.0
    text = json.dumps(system_blocks, default=str) + user_message
    input_tokens = len(text) / 2
    return (
        input_tokens * pricing.input_usd_per_mtok + max_tokens * pricing.output_usd_per_mtok
    ) / 1_000_000


def prompt_hash(system_blocks: Any, user_message: str) -> str:
    payload = json.dumps(
        {"system": system_blocks, "user": user_message}, sort_keys=True, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def append_log(entry: dict[str, Any], path: Path | None = None) -> Path:
    target = path or log_path()
    line = json.dumps(entry, sort_keys=True)
    if str(target) == "off":
        return target
    if str(target) == "-":
        print(line, flush=True)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def running_total_usd(path: Path | None = None) -> float:
    target = path or log_path()
    if not target.is_file():
        return 0.0
    total = 0.0
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            total += float(json.loads(line).get("estimated_cost_usd", 0.0))
        except (ValueError, TypeError):
            continue
    return total


def _flatten_system_blocks(system_blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for block in system_blocks:
        if isinstance(block, dict):
            text = block.get("text")
            if text:
                parts.append(str(text))
        elif isinstance(block, str):
            parts.append(block)
    return "\n\n".join(parts)


@dataclass
class CallResult:
    parsed: Any
    message: Any
    usage: Any
    cost_usd: float
    latency_ms: int


class LLMClient:
    """Drop-in replacement backed by Groq (primary) and Gemini (fallback)."""

    def __init__(self, sdk_client: Any = None, model: str = DEFAULT_MODEL, guard: CallGuard | None = None) -> None:
        load_env()
        self.guard = guard or PROCESS_GUARD
        self._client = sdk_client
        self._groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self._groq_model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
        self._gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self._gemini_model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        self.model = self._groq_model if self._groq_key else self._gemini_model

    def complete(
        self,
        system_blocks: list[dict[str, Any]],
        user_message: str,
        output_format: Any,
        *,
        max_tokens: int = 4096,
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        log: Path | None = None,
    ) -> CallResult:
        self.guard.before_call()

        # Preserve compatibility if a test injects a fake SDK client.
        if self._client is not None:
            started = time.perf_counter()
            message = self._client.messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                system=system_blocks,
                messages=[{"role": "user", "content": user_message}],
                output_format=output_format,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            usage = message.usage
            cost = estimate_cost_usd(self.model, usage)
            return CallResult(
                parsed=message.parsed_output,
                message=message,
                usage=usage,
                cost_usd=cost,
                latency_ms=latency_ms,
            )

        providers: list[tuple[str, str, str, str, int]] = []
        if self._groq_key:
            providers.append(("groq", GROQ_CHAT_URL, self._groq_key, self._groq_model, 12))
        if self._gemini_key:
            providers.append(("gemini", GEMINI_CHAT_URL, self._gemini_key, self._gemini_model, 15))

        if not providers:
            raise RuntimeError("Neither GROQ_API_KEY nor GEMINI_API_KEY is set.")

        schema_json = ""
        if hasattr(output_format, "model_json_schema"):
            schema_json = json.dumps(output_format.model_json_schema())

        system_text = _flatten_system_blocks(system_blocks)
        if schema_json:
            system_text += (
                "\n\nRespond ONLY with a valid JSON object matching this exact JSON Schema:\n"
                + schema_json
            )

        base_payload: dict[str, Any] = {
            "temperature": 0,
            "max_tokens": min(max_tokens, 8192),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_message},
            ],
        }

        started = time.perf_counter()
        last_exc: BaseException | None = None
        used_model = self.model
        raw: dict[str, Any] | None = None

        for name, url, api_key, model_name, timeout_s in providers:
            payload = dict(base_payload, model=model_name)
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "VeriSQL/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                used_model = model_name
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                logger.warning("LLM provider %s (%s) failed with %s; trying next fallback", name, model_name, exc)
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in _RETRYABLE_STATUSES:
                    # Still fall back on auth errors if another provider is configured
                    if exc.code not in (401, 403):
                        raise
                continue

        if raw is None:
            self.guard.after_call(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": used_model,
                    "usage_unknown": True,
                    "error": type(last_exc).__name__ if last_exc else "UnknownError",
                    "estimated_cost_usd": 0.0,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "prompt_sha256": prompt_hash(system_blocks, user_message),
                },
                log,
            )
            raise last_exc if last_exc is not None else RuntimeError("All LLM providers failed.")

        latency_ms = int((time.perf_counter() - started) * 1000)

        content = raw["choices"][0]["message"]["content"]
        data = json.loads(content, strict=False)
        if hasattr(output_format, "model_validate"):
            parsed = output_format.model_validate(data)
        else:
            parsed = data

        raw_usage = raw.get("usage") or {}
        usage = SimpleNamespace(
            input_tokens=int(raw_usage.get("prompt_tokens", 0)),
            output_tokens=int(raw_usage.get("completion_tokens", 0)),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
        cost = estimate_cost_usd(used_model, usage)

        self.guard.after_call(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": used_model,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "estimated_cost_usd": cost,
                "latency_ms": latency_ms,
                "prompt_sha256": prompt_hash(system_blocks, user_message),
            },
            log,
        )

        message = SimpleNamespace(parsed_output=parsed, usage=usage, raw=raw)
        return CallResult(
            parsed=parsed,
            message=message,
            usage=usage,
            cost_usd=cost,
            latency_ms=latency_ms,
        )