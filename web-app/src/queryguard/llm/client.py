"""Thin wrapper over Gemini's OpenAI-compatible API (with Anthropic-compatible interface).

Keeps the exact same CallGuard, cost accounting, JSONL logging, and CallResult
contract expected by pipeline.py, generate.py, and the FastAPI app — while
running on Gemini (`GEMINI_API_KEY`) with zero extra dependencies.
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

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_REQUESTS = 50
MAX_CALLS_PER_QUESTION = 4
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10

GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


@dataclass(frozen=True)
class ModelPricing:
    """USD per million tokens (kept minimal for ledger compatibility)."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float


PRICING: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "gemini-3.5-flash-lite": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "gemini-helium": ModelPricing(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0),
    "claude-sonnet-5": ModelPricing(input_usd_per_mtok=2.00, output_usd_per_mtok=10.00),
    "claude-haiku-4-5": ModelPricing(input_usd_per_mtok=1.00, output_usd_per_mtok=5.00),
}


def sdk_error_types() -> tuple[type[BaseException], ...]:
    """Return error types that callers may classify as API errors."""
    return (urllib.error.URLError, urllib.error.HTTPError)


def is_auth_failure(exc: BaseException | None) -> bool:
    """True when the provider rejected the API key (401/403)."""
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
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
    """Drop-in replacement backed by Gemini's OpenAI-compatible Chat Completions API."""

    def __init__(self, sdk_client: Any = None, model: str = DEFAULT_MODEL, guard: CallGuard | None = None) -> None:
        load_env()
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.model = env_model or (DEFAULT_MODEL if model.startswith("claude-") else model)
        self.guard = guard or PROCESS_GUARD
        self._client = sdk_client
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()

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

        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        schema_json = ""
        if hasattr(output_format, "model_json_schema"):
            schema_json = json.dumps(output_format.model_json_schema())

        system_text = _flatten_system_blocks(system_blocks)
        if schema_json:
            system_text += (
                "\n\nRespond ONLY with a valid JSON object matching this exact JSON Schema:\n"
                + schema_json
            )

        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": min(max_tokens, 8192),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_message},
            ],
        }

        req = urllib.request.Request(
            GEMINI_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "VeriSQL/1.0",
            },
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self.guard.after_call(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": self.model,
                    "usage_unknown": True,
                    "error": type(exc).__name__,
                    "estimated_cost_usd": 0.0,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "prompt_sha256": prompt_hash(system_blocks, user_message),
                },
                log,
            )
            raise
        latency_ms = int((time.perf_counter() - started) * 1000)

        content = raw["choices"][0]["message"]["content"]
        if hasattr(output_format, "model_validate_json"):
            parsed = output_format.model_validate_json(content)
        else:
            parsed = json.loads(content)

        raw_usage = raw.get("usage") or {}
        usage = SimpleNamespace(
            input_tokens=int(raw_usage.get("prompt_tokens", 0)),
            output_tokens=int(raw_usage.get("completion_tokens", 0)),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
        cost = estimate_cost_usd(self.model, usage)

        self.guard.after_call(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": self.model,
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