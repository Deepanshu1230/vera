"""
llm_client.py — thin, dependency-light wrapper around whichever LLM you use to compose messages.

Supports:
  - "groq"       (free tier, no card — recommended default: console.groq.com/keys)
  - "gemini"     (free tier via Google AI Studio: aistudio.google.com/apikey)
  - "anthropic"  (Claude — no standing free tier, needs billing)
  - "openai"     (GPT — no standing free tier, needs billing)
  - "mock"       (no API calls — deterministic canned output, useful for local wiring tests)

Configured entirely via environment variables so bot.py never has provider-specific code:

  LLM_PROVIDER   = anthropic | openai | groq | gemini | mock      (default: mock)
  LLM_MODEL      = e.g. "claude-sonnet-4-6" / "gpt-4o-mini" / "openai/gpt-oss-120b"
  LLM_API_KEY    = your provider API key

Everything goes through `complete_json(system, user, max_tokens, deadline)` which returns
the raw text the model produced. `deadline`, when given, is an absolute time.monotonic()
cutoff: retries only happen if there's enough time left before it to plausibly finish
another attempt. This matters because bot.py's /v1/tick and /v1/reply have a hard 30s
budget from the judge — a rate-limit retry must never be allowed to blow past that.
generate_submission.py doesn't pass a deadline, so it retries patiently with full sleeps.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import urllib.error

TIMEOUT_SECONDS = 25
MAX_RETRIES = 5


class LLMError(RuntimeError):
    pass


def _provider() -> str:
    return os.environ.get("LLM_PROVIDER", "mock").lower()


def _model() -> str:
    provider = _provider()
    default_models = {
        "anthropic": "claude-sonnet-4-6",
        "openai": "gpt-4o-mini",
        "groq": "openai/gpt-oss-120b",
        "gemini": "gemini-2.5-flash",
        "mock": "mock-model",
    }
    return os.environ.get("LLM_MODEL", default_models.get(provider, "mock-model"))


def _post_json(url: str, headers: dict, payload: dict, timeout: float = TIMEOUT_SECONDS) -> dict:
    data = json.dumps(payload).encode("utf-8")
    # Some providers (Groq's Cloudflare front-end in particular) reject the default
    # "Python-urllib/3.x" User-Agent as a bot signature (Cloudflare error 1010).
    # A plain browser-like UA avoids that without changing anything else.
    headers = {**headers, "User-Agent": "Mozilla/5.0 (compatible; VeraBot/1.0)"}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise LLMError(f"{_provider()} API error {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"{_provider()} API unreachable: {e}") from e
    except OSError as e:
        raise LLMError(f"{_provider()} timed out: {e}") from e


def _post_json_with_retry(url: str, headers: dict, payload: dict, deadline: float | None = None) -> dict:
    """
    Like _post_json, but retries on a 429 rate-limit response, sleeping for however
    long the provider's error message says to wait (Groq includes this as
    "Please try again in X.Ys" inside the error body).

    If `deadline` (an absolute time.monotonic() cutoff) is given, a retry only happens
    if there's enough time left to plausibly finish it — otherwise we raise immediately
    rather than sleep past a caller's hard timeout (e.g. the judge's 30s /v1/tick budget).
    Callers with no deadline (offline scripts) get the full patient retry behavior.
    """
    last_error: LLMError | None = None
    for attempt in range(MAX_RETRIES):
        try:
            left = TIMEOUT_SECONDS if deadline is None else max(1.0, min(TIMEOUT_SECONDS, deadline - time.monotonic()))
            return _post_json(url, headers, payload, left)
        except LLMError as e:
            msg = str(e)
            if "429" not in msg and "rate_limit" not in msg:
                raise  # not a rate-limit error — don't retry, fail immediately
            last_error = e
            wait_match = re.search(r"try again in ([\d.]+)s", msg)
            wait_seconds = float(wait_match.group(1)) + 2 if wait_match else 15.0

            if deadline is not None:
                remaining = deadline - time.monotonic()
                # Need the wait itself plus a little slack for the next request to run.
                if remaining < wait_seconds + 3:
                    raise  # not enough time left in this caller's budget — give up now
            if attempt < MAX_RETRIES - 1:
                time.sleep(wait_seconds)
    raise last_error


def complete_json(system_prompt: str, user_prompt: str, max_tokens: int = 900,
                   deadline: float | None = None) -> str:
    """
    Sends a system + user prompt to the configured LLM and returns the raw text response.
    Callers should instruct the model (via system_prompt) to return ONLY a JSON object,
    then parse the returned string themselves — different providers have different levels
    of native "JSON mode" support, so we keep this uniform via prompting.

    `deadline`: optional absolute time.monotonic() cutoff — see _post_json_with_retry.
    """
    provider = _provider()
    api_key = os.environ.get("LLM_API_KEY", "")
    model = _model()

    if provider == "mock":
        return _mock_response(user_prompt)

    if provider == "anthropic":
        if not api_key:
            raise LLMError("LLM_API_KEY is not set for provider=anthropic")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0,
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        result = _post_json_with_retry("https://api.anthropic.com/v1/messages", headers, payload, deadline)
        parts = result.get("content", [])
        text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
        if not text:
            raise LLMError(f"Unexpected Anthropic response shape: {result}")
        return text

    if provider == "openai":
        if not api_key:
            raise LLMError("LLM_API_KEY is not set for provider=openai")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        result = _post_json_with_retry("https://api.openai.com/v1/chat/completions", headers, payload, deadline)
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected OpenAI response shape: {result}") from e

    if provider == "groq":
        # Groq's API is OpenAI-compatible (same request/response shape, different host).
        # Free tier on openai/gpt-oss-120b: 8,000 tokens/minute, 1,000 requests/day.
        # reasoning_effort=low keeps the model from burning the token budget on internal
        # reasoning before it ever writes the JSON we actually asked for.
        # Get a key at https://console.groq.com/keys
        if not api_key:
            raise LLMError("LLM_API_KEY is not set for provider=groq")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning_effort": "low",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        result = _post_json_with_retry("https://api.groq.com/openai/v1/chat/completions", headers, payload, deadline)
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Groq response shape: {result}") from e

    if provider == "gemini":
        # Free tier via Google AI Studio: no credit card, rate-limited per project/model.
        # Get a key at https://aistudio.google.com/apikey
        if not api_key:
            raise LLMError("LLM_API_KEY is not set for provider=gemini")
        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
        }
        headers = {"Content-Type": "application/json"}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        result = _post_json_with_retry(url, headers, payload, deadline)
        try:
            parts = result["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Gemini response shape: {result}") from e

    raise LLMError(f"Unknown LLM_PROVIDER: {provider!r} (use anthropic | openai | groq | gemini | mock)")


def _mock_response(user_prompt: str) -> str:
    """
    Deterministic placeholder so bot.py, composer.py and the FastAPI wiring can be
    tested end-to-end (judge_simulator.py, curl, etc.) without an API key.
    Replace with a real provider before submitting.
    """
    return json.dumps({
        "body": "Quick nudge from Vera — this is a MOCK response. Set LLM_PROVIDER and LLM_API_KEY to compose real messages.",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": "mock:placeholder",
        "rationale": "LLM_PROVIDER=mock — no real composition performed."
    })