"""
bot.py — the candidate bot's HTTP server (testing-brief.md §2, §7).

Exposes exactly the 5 required endpoints:
    POST /v1/context   — receive context pushes (idempotent by (scope, context_id, version))
    POST /v1/tick      — periodic wake-up; bot may proactively message merchants/customers
    POST /v1/reply     — respond to a merchant/customer reply, synchronously, within 30s
    GET  /v1/healthz   — liveness probe
    GET  /v1/metadata  — bot identity

Plus the optional POST /v1/teardown (testing-brief.md §11) to wipe state at test end.

Run locally:
    export LLM_PROVIDER=anthropic
    export LLM_API_KEY=sk-ant-...
    export LLM_MODEL=claude-sonnet-4-6
    uvicorn bot:app --host 0.0.0.0 --port 8080

Test locally without any API key (wiring/schema check only):
    uvicorn bot:app --host 0.0.0.0 --port 8080   # LLM_PROVIDER defaults to "mock"
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from composer import compose
from conversation_handlers import ConversationState, respond as conv_respond

app = FastAPI(title="Vera-rebuild bot")
START_TIME = time.time()

MAX_ACTIONS_PER_TICK = 20  # testing-brief.md §5

# ---------------------------------------------------------------------------
# In-memory state. Fine per the brief ("storing in memory is fine; just don't
# restart between calls"). Swap for Redis/SQLite if you need real persistence
# across restarts during a long test window.
# ---------------------------------------------------------------------------
contexts: dict[tuple[str, str], dict] = {}          # (scope, context_id) -> {"version": int, "payload": dict}
conversations: dict[str, ConversationState] = {}     # conversation_id -> ConversationState
sent_suppression_keys: set[str] = set()              # dedup across ticks (testing-brief.md anti-repetition)


def _get_payload(scope: str, context_id: Optional[str]) -> Optional[dict]:
    if not context_id:
        return None
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# GET /v1/healthz
# ---------------------------------------------------------------------------
@app.api_route("/v1/healthz", methods=["GET", "HEAD"])
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _cid) in contexts.keys():
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


# ---------------------------------------------------------------------------
# GET /v1/metadata
# ---------------------------------------------------------------------------
@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": os.environ.get("TEAM_NAME", "Your Team Name"),
        "team_members": os.environ.get("TEAM_MEMBERS", "You").split(","),
        "model": os.environ.get("LLM_MODEL", "unset"),
        "approach": "Single-prompt LLM composer over the 4-context framework, with a "
                    "rules-based pre/post layer for auto-reply detection, intent-transition "
                    "routing, anti-repetition, and graceful conversation exit.",
        "contact_email": os.environ.get("CONTACT_EMAIL", "you@example.com"),
        "version": "0.1.0",
        "submitted_at": os.environ.get("SUBMITTED_AT", _now_iso()),
    }


# ---------------------------------------------------------------------------
# POST /v1/context
# ---------------------------------------------------------------------------
class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in ("category", "merchant", "customer", "trigger"):
        return {"accepted": False, "reason": "invalid_scope", "details": f"unknown scope {body.scope!r}"}

    key = (body.scope, body.context_id)
    current = contexts.get(key)
    if current and current["version"] >= body.version:
        # Idempotent no-op on same version; explicit conflict on a *lower* version push.
        if current["version"] == body.version:
            return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": _now_iso()}
        return {"accepted": False, "reason": "stale_version", "current_version": current["version"]}

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": _now_iso()}


# ---------------------------------------------------------------------------
# POST /v1/tick
# ---------------------------------------------------------------------------
class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []



TICK_TIME_BUDGET_SECONDS = 25.0   # leaves ~5s slack under the judge's 30s hard timeout
REPLY_TIME_BUDGET_SECONDS = 25.0

@app.post("/v1/tick")
def tick(body: TickBody):
    actions: list[dict] = []
    deadline = time.monotonic() + TICK_TIME_BUDGET_SECONDS

    for trigger_id in body.available_triggers:
        if len(actions) >= MAX_ACTIONS_PER_TICK:
            break
        if time.monotonic() >= deadline:
            # Running low on our 30s budget — stop here and return what we have.
            # Triggers we didn't get to keep their suppression_key unused, so they're
            # still eligible next tick rather than lost.
            break

        trigger = _get_payload("trigger", trigger_id)
        if not trigger:
            continue

        suppression_key = trigger.get("suppression_key", "")
        if suppression_key and suppression_key in sent_suppression_keys:
            continue

        merchant_id = trigger.get("merchant_id")
        merchant = _get_payload("merchant", merchant_id)
        if not merchant:
            continue

        category_slug = merchant.get("category_slug")
        category = _get_payload("category", category_slug)
        if not category:
            continue

        customer = None
        customer_id = trigger.get("customer_id")
        if customer_id:
            customer = _get_payload("customer", customer_id)

        result = compose(category, merchant, trigger, customer, deadline=deadline)
        if not result.get("body"):
            continue

        conversation_id = f"conv_{merchant_id}_{trigger_id}"
        state = conversations.setdefault(conversation_id, ConversationState(
            conversation_id=conversation_id, merchant_id=merchant_id, customer_id=customer_id,
        ))
        state.add_turn(result["send_as"], result["body"])

        merchant.setdefault("conversation_history", []).append({
            "ts": body.now, "from": result["send_as"], "body": result["body"], "engagement": "sent",
        })

        if suppression_key:
            sent_suppression_keys.add(suppression_key)

        actions.append({
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": result["send_as"],
            "trigger_id": trigger_id,
            "template_name": f"vera_{trigger.get('kind', 'generic')}_v1",
            "template_params": [merchant.get("identity", {}).get("name", "")],
            "body": result["body"],
            "cta": result["cta"],
            "suppression_key": result["suppression_key"],
            "rationale": result["rationale"],
        })

    return {"actions": actions}


# ---------------------------------------------------------------------------
# POST /v1/reply
# ---------------------------------------------------------------------------
class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int

@app.post("/v1/reply")
def reply(body: ReplyBody):
    state = conversations.setdefault(body.conversation_id, ConversationState(
        conversation_id=body.conversation_id, merchant_id=body.merchant_id, customer_id=body.customer_id,
    ))

    if state.ended:
        return {"action": "end", "rationale": "Conversation was already gracefully ended."}

    deadline = time.monotonic() + REPLY_TIME_BUDGET_SECONDS
    result = conv_respond(state, body.message, deadline=deadline)

    if result.get("action") == "send" and state.merchant_id:
        merchant = _get_payload("merchant", state.merchant_id)
        if merchant is not None:
            merchant.setdefault("conversation_history", []).append({
                "ts": body.received_at, "from": "vera", "body": result["body"], "engagement": "sent",
            })

    return result

# ---------------------------------------------------------------------------
# POST /v1/teardown  (optional — testing-brief.md §11)
# ---------------------------------------------------------------------------
@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    return {"status": "wiped"}
