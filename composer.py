"""
composer.py — turns (category, merchant, trigger, customer?) into a ComposedMessage.

This is the heart of the challenge: challenge-brief.md §5 defines the contract,
§9-11 define the voice/anti-pattern rules, and §10 defines the compulsion levers.
Everything below is just making sure an LLM call actually respects those rules,
and validating what comes back before it's ever sent anywhere.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from llm_client import complete_json, LLMError

VALID_CTA = {"binary_yes_stop", "open_ended", "none"}
VALID_SEND_AS = {"vera", "merchant_on_behalf"}

SYSTEM_PROMPT = """You are the composition engine for Vera, magicpin's WhatsApp merchant-AI assistant.
You write ONE outbound WhatsApp message given four structured context layers: a business
CATEGORY, a specific MERCHANT, the TRIGGER event that justifies messaging right now, and
optionally a CUSTOMER (when the message is being sent to the merchant's own customer on
the merchant's behalf).

Hard rules — violating any of these is a failed composition:
1. Anchor on at least one concrete, verifiable fact taken directly from the given contexts
   (a number, a date, a headline, a peer stat). Never write generic filler like "10% off"
   or "grow your sales" when a specific figure is available.
2. Match the category's voice exactly: tone, allowed vocabulary, and taboo words/phrases.
   Clinical/peer categories (dentists, doctors, lawyers) must NOT sound promotional.
3. Personalize to this exact merchant: use their real name, their real offers/numbers/
   signals, their conversation history tone, and their stated language preference.
   Hindi-English code-mix ("hi-en") is encouraged when the merchant's languages include "hi"
   and the category's code_mix allows it — do not force pure English on a hi-en merchant.
4. State clearly, in the message itself, why you are sending this NOW — tie it back to the
   trigger's kind and payload. Do not send a generic "check your profile" message that
   could apply on any day.
5. Use at least one compulsion lever: specificity/verifiability, loss aversion, social proof,
   effort externalization, curiosity, reciprocity, asking the merchant a direct question, or
   a single binary commitment. Prefer social proof and "asking the merchant" — they're
   underused today.
6. Exactly ONE call-to-action, at the end of the message, never buried and never multi-choice
   ("reply YES for X, NO for Y" is forbidden). For pure-information triggers, no CTA is fine.
7. NEVER invent data. If a fact is not present in the given contexts (no citation, no
   competitor name, no number), do not mention it.
8. No long preambles ("I hope you're doing well..."), no re-introducing yourself if
   conversation_history already shows prior turns, no promotional-hype tone
   ("AMAZING DEAL!!"), no sending anything that duplicates a body already present in this
   merchant's conversation_history verbatim.
9. If scope is customer-facing (a CUSTOMER context is given), the message is sent from the
   merchant's own WhatsApp number on the merchant's behalf: use the merchant's actual active
   offers and the customer's actual name/state/preferences. Do not overclaim (no "guaranteed",
   no "cure", no medical claims) regardless of category.
10. WhatsApp 24h window: if conversation_history for this merchant/customer is empty, treat
    this as a first-touch template-style message (short, parameterizable, no assumption of
    prior context). If there is history, you can write more conversationally.

You must respond with ONLY a single JSON object — no markdown fences, no commentary before
or after — with exactly these keys:
{
  "body": "<the WhatsApp message text>",
  "cta": "binary_yes_stop" | "open_ended" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<copy the trigger's suppression_key verbatim>",
  "rationale": "<one or two sentences: why this message, what it should achieve, which rule/lever you leaned on>"
}
"""


def _safe(d: Optional[dict], *path, default=None):
    """Nested-dict getter that never raises."""
    cur = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def _slim(value, ref, key=""):
    """Shrink context: keep the first 3 list items, plus any the trigger refers to or active offers."""
    if isinstance(value, dict):
        return {k: _slim(v, ref, k) for k, v in value.items()}
    if isinstance(value, list):
        if key == "conversation_history":
            value = value[-3:]
        else:
            value = [v for i, v in enumerate(value) if i < 3 or (isinstance(v, dict) and (
                v.get("status") == "active" or (v.get("id") and str(v["id"]) in ref)))]
        return [_slim(v, ref) for v in value]
    return value


def _fallback(merchant, trigger):
    """Used when the LLM fails. Only states facts present in the merchant context."""
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    name = identity.get("owner_first_name") or identity.get("name")
    views, calls = perf.get("views"), perf.get("calls")
    if not name or views is None or calls is None:
        return None
    days = perf.get("window_days")
    period = f" in the last {days} days" if days else ""
    offer = next((o.get("title") for o in merchant.get("offers") or []
                  if isinstance(o, dict) and o.get("status") == "active" and o.get("title")), None)
    about = f" about your offer '{offer}'" if offer else ""
    return {
        "body": f"Hi {name}, your listing shows {views} views and {calls} calls{period}. "
                f"Want me to draft a post{about} for you to review? Reply YES.",
        "cta": "binary_yes_stop",
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "LLM unavailable; fallback built from merchant performance data.",
    }


def _build_user_prompt(category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> str:
    ref = json.dumps(trigger, ensure_ascii=False)
    sections = [
        "## CATEGORY CONTEXT",
        json.dumps(_slim(category, ref), ensure_ascii=False, separators=(",", ":")),
        "",
        "## MERCHANT CONTEXT",
        json.dumps(_slim(merchant, ref), ensure_ascii=False, separators=(",", ":")),
        "",
        "## TRIGGER CONTEXT (why message now)",
        json.dumps(_slim(trigger, ref), ensure_ascii=False, separators=(",", ":")),
    ]
    if customer:
        sections += [
            "",
            "## CUSTOMER CONTEXT (this message goes to the merchant's customer, on the merchant's behalf)",
            json.dumps(_slim(customer, ref), ensure_ascii=False, separators=(",", ":")),
        ]
    sections += [
        "",
        f"Merchant's language preference: {_safe(merchant, 'identity', 'languages', default=['en'])}",
        f"send_as should be: {'merchant_on_behalf' if customer else 'vera'}",
        f"suppression_key to copy verbatim: {trigger.get('suppression_key', '')}",
        "",
        "Compose the single best next WhatsApp message now. Respond with ONLY the JSON object.",
    ]
    return "\n".join(sections)


def _extract_json(raw: str) -> dict:
    """LLMs sometimes wrap JSON in prose or code fences despite instructions — recover it."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError(f"Could not extract JSON from LLM output: {raw[:300]!r}")


def _validate_and_normalize(parsed: dict, trigger: dict, customer: Optional[dict]) -> dict:
    body = str(parsed.get("body", "")).strip()
    if not body:
        raise ValueError("LLM returned an empty body")

    cta = parsed.get("cta", "open_ended")
    if cta not in VALID_CTA:
        cta = "open_ended"

    send_as = parsed.get("send_as") or ("merchant_on_behalf" if customer else "vera")
    if send_as not in VALID_SEND_AS:
        send_as = "merchant_on_behalf" if customer else "vera"

    suppression_key = parsed.get("suppression_key") or trigger.get("suppression_key", "")
    rationale = str(parsed.get("rationale", "")).strip() or "Composed from category+merchant+trigger context."

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


def already_sent(body: str, merchant: dict) -> bool:
    """Anti-repetition guard: never resend a body verbatim (challenge-brief.md §11, testing-brief §10)."""
    history = merchant.get("conversation_history") or []
    return any(turn.get("body", "").strip() == body.strip() for turn in history if turn.get("from") in ("vera", "merchant_on_behalf"))


def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None,
            deadline: Optional[float] = None) -> dict:
    """
    The composition contract from challenge-brief.md §5.
    Returns a dict with keys: body, cta, send_as, suppression_key, rationale.
    Deterministic (temperature=0 in llm_client) given the same inputs.

    `deadline`: optional absolute time.monotonic() cutoff, forwarded to the LLM client so
    a rate-limit retry never eats into a caller's hard response-time budget (e.g. bot.py's
    /v1/tick, which the judge times out at 30s).
    """
    user_prompt = _build_user_prompt(category, merchant, trigger, customer)

    try:
        raw = complete_json(SYSTEM_PROMPT, user_prompt, deadline=deadline)
        parsed = _extract_json(raw)
        result = _validate_and_normalize(parsed, trigger, customer)
    except (LLMError, ValueError, json.JSONDecodeError) as e:
        print(f"compose failed: {e}", flush=True)
        fallback = None if customer else _fallback(merchant, trigger)
        if fallback and not already_sent(fallback["body"], merchant):
            return fallback
        # Fail safe rather than fail loud: an empty actions list is always a valid /v1/tick
        # response, so callers can treat a composition failure (including "ran out of time
        # budget") as "nothing to send this tick" rather than a crash.
        return {
            "body": "",
            "cta": "none",
            "send_as": "merchant_on_behalf" if customer else "vera",
            "suppression_key": trigger.get("suppression_key", ""),
            "rationale": f"composition_failed: {e}",
        }

    # Anti-repetition: if the LLM produced something already sent verbatim, mark it dead
    # rather than let a duplicate ship (testing-brief.md §10: -2 penalty per repeat).
    if already_sent(result["body"], merchant):
        result["body"] = ""
        result["rationale"] = "suppressed_duplicate: identical body already in conversation_history"

    return result