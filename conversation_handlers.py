"""
conversation_handlers.py — the optional multi-turn tiebreaker (challenge-brief.md §7.4)
and the machinery /v1/reply needs (testing-brief.md §2.3, §4 Phase 2/4).

Implements the three "open challenges" the brief calls out explicitly:
  1. Auto-reply detection vs. real merchant replies (brief §12.1)
  2. Intent-transition handling — "yes let's do it" should skip straight to action (§12.2)
  3. Knowing when to stop — graceful exit on "not interested" or repeated silence (§12.5)

Also covers the Phase-4 replay scenarios from testing-brief.md §4:
  - "Auto-reply hell" (same canned text 4x)
  - "Intent transition" (qualify -> commit)
  - "Hostile / off-topic" (stay polite, stay on-mission)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from llm_client import complete_json, LLMError

MAX_TURNS = 5
AUTO_REPLY_REPEAT_THRESHOLD = 3  # same merchant text 3+ times => treat as canned auto-reply

# Merchants we already tried to reach past an auto-reply. Kept outside ConversationState
# because the same merchant can show up under a new conversation_id.
auto_reply_probed: set[str] = set()

# Common WhatsApp Business canned-autoreply openers (English + Hindi), used as a fast
# heuristic in addition to the "seen 3+ times" rule so we can react on the *first* sighting.
AUTO_REPLY_PATTERNS = [
    r"thank you for (contacting|reaching out|your message)",
    r"we (will|shall) get back to you",
    r"aapki jaankari ke liye (bahut[- ]?)?shukriya",
    r"hamari team tak pahuncha",
    r"i am an automated (assistant|response)",
    r"main ek automated assistant",
    r"currently (unavailable|closed|away)",
    r"business hours",
]

NOT_INTERESTED_PATTERNS = [
    r"\bnot interested\b", r"\bstop\b", r"\bno thanks?\b", r"\bnahi chahiye\b",
    r"\bband karo\b", r"\bunsubscribe\b", r"\bleave me alone\b",
]

INTENT_COMMIT_PATTERNS = [
    r"\blet'?s do it\b", r"\bgo ahead\b", r"\bi want to join\b", r"\byes,? (please )?start\b",
    r"\bok(ay)? (let'?s|lets) (start|go|do)\b", r"\bsign me up\b", r"\bhaan kar do\b",
    r"\bhaan shuru karo\b", r"\byes proceed\b",
]

ABUSE_PATTERNS = [
    r"\bidiot\b", r"\bstupid\b", r"\buseless\b", r"\bshut up\b",
    # deliberately conservative — real deployments should use a proper moderation model
]

# Claims of actions the bot cannot actually perform.
FALSE_CLAIM = re.compile(
    r"\b(i(['’]ve| have)( just)? (sent|emailed|shared|created|launched|updated|scheduled|activated)"
    r"|(sent|emailed) you|sending (you|it|the))\b",
    re.IGNORECASE,
)


def _matches_any(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in patterns)


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    turns: list[dict] = field(default_factory=list)  # [{from, body}]
    unanswered_nudges: int = 0
    ended: bool = False
    auto_reply_probe_sent: bool = False  # have we already tried once to reach a human?

    def add_turn(self, from_role: str, body: str) -> None:
        self.turns.append({"from": from_role, "body": body})

    def merchant_message_count(self, body: str) -> int:
        return sum(1 for t in self.turns if t["from"] == "merchant" and t["body"].strip() == body.strip())

    def bot_turn_count(self) -> int:
        return sum(1 for t in self.turns if t["from"] in ("vera", "merchant_on_behalf"))

    def as_transcript(self) -> str:
        lines = []
        for t in self.turns:
            speaker = "MERCHANT" if t["from"] == "merchant" else "VERA"
            lines.append(f"[{speaker}] {t['body']}")
        return "\n".join(lines)


REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's merchant-AI assistant, continuing a live WhatsApp
conversation with a merchant (or their customer). You are given the conversation so far and
the merchant's latest message. Produce the single best next message.

Rules (same as first-touch composition):
- One clear reason for this reply, one CTA at most, no re-introducing yourself.
- Use only facts that appear in the conversation. Never invent numbers, offers or events.
- Never repeat a message body already shown in the transcript.
- If the merchant commits ("let's do it" / "go ahead"), do not ask another qualifying question.
  State the concrete next step and ask them to reply CONFIRM.
- You cannot send emails or links, or change listings or campaigns. Never say you have done so.
- If the merchant asks an unrelated question, answer briefly and politely, then steer back to
  the original purpose in the same message — do not ignore them and do not get derailed.
- If the merchant is rude, stay calm and professional; do not mirror hostility.

Respond with ONLY a JSON object:
{"body": "<message text>", "cta": "binary_yes_stop" | "open_ended" | "none", "rationale": "<why>"}
"""


def _llm_reply(state: ConversationState, merchant_message: str, deadline: Optional[float] = None) -> dict:
    user_prompt = (
        f"Conversation so far:\n{state.as_transcript()}\n\n"
        f"Merchant's latest message: {merchant_message!r}\n\n"
        "Produce the next message as JSON."
    )
    try:
        raw = complete_json(REPLY_SYSTEM_PROMPT, user_prompt, deadline=deadline)
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        parsed = json.loads(raw)
        body = str(parsed.get("body", "")).strip()
        cta = parsed.get("cta", "open_ended")
        if cta not in ("binary_yes_stop", "open_ended", "none"):
            cta = "open_ended"
        rationale = str(parsed.get("rationale", "")).strip() or "Continued conversation."
        if not body:
            raise ValueError("empty body from LLM")
        if FALSE_CLAIM.search(body):
            body = ("Great. Next step: I'll prepare a draft here for you to review. "
                    "Nothing goes live until you approve it. Reply CONFIRM to proceed.")
            cta = "binary_yes_stop"
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}
    except (LLMError, ValueError, json.JSONDecodeError) as e:
        print(f"reply failed: {e}", flush=True)
        return {"action": "wait", "wait_seconds": 900, "rationale": f"reply_composition_failed: {e}"}


def respond(state: ConversationState, merchant_message: str, deadline: Optional[float] = None) -> dict:
    """
    Given the conversation so far + the merchant's latest message, produce the next action.
    Returns one of the three shapes testing-brief.md §2.3 requires:
      {"action": "send", "body": ..., "cta": ..., "rationale": ...}
      {"action": "wait", "wait_seconds": ..., "rationale": ...}
      {"action": "end", "rationale": ...}

    `deadline`: optional absolute time.monotonic() cutoff forwarded to the LLM client, since
    the judge marks a /v1/reply that takes over 30s as `bot_silent` (testing-brief.md §2.3).
    """
    state.add_turn("merchant", merchant_message)

    # 1. Graceful exit — merchant explicitly signals not interested.
    if _matches_any(merchant_message, NOT_INTERESTED_PATTERNS):
        state.ended = True
        return {"action": "end", "rationale": "Merchant signaled not interested; exiting gracefully."}

    # 2. Auto-reply detection (brief §12.1, testing-brief Phase-4 "auto-reply hell").
    # Detected via known canned phrasing OR the same exact merchant text repeating
    # (testing-brief hint: "same message verbatim 3+ times = auto-reply").
    repeat_count = state.merchant_message_count(merchant_message)
    looks_canned = _matches_any(merchant_message, AUTO_REPLY_PATTERNS)
    if looks_canned or repeat_count >= AUTO_REPLY_REPEAT_THRESHOLD:
        key = state.merchant_id or state.conversation_id
        if state.auto_reply_probe_sent or key in auto_reply_probed:
            state.ended = True
            return {"action": "end",
                    "rationale": "Auto-reply confirmed (canned phrasing / repeated verbatim text) "
                                 "and a human hand-off was already attempted once; exiting gracefully "
                                 "rather than burning further turns on a WhatsApp Business bot."}
        state.auto_reply_probe_sent = True
        auto_reply_probed.add(key)
        body = ("Samajh gayi — lagta hai yeh auto-reply hai. Kya main directly owner/manager se "
                "connect kar sakti hoon, ya 2 min ka time chahiye?")
        return {"action": "send", "body": body, "cta": "open_ended",
                "rationale": "Suspected auto-reply (canned phrasing or repeat message); trying once "
                             "to reach a human before disengaging."}

    # 3. Intent transition — explicit commit skips straight to action (brief §12.2, Pattern D).
    if _matches_any(merchant_message, INTENT_COMMIT_PATTERNS):
        result = _llm_reply(state, merchant_message, deadline=deadline)
        result["rationale"] = ("Detected explicit commit intent ('let's do it' / 'go ahead') — "
                                "routing straight to action instead of another qualifying question. "
                                + result.get("rationale", ""))
        if result["action"] == "send":
            state.add_turn("vera", result["body"])
        return result

    # 4. Hostile/off-topic — stay polite, stay on-mission (Phase-4 scenario 3).
    if _matches_any(merchant_message, ABUSE_PATTERNS):
        result = _llm_reply(state, merchant_message, deadline=deadline)
        result["rationale"] = "Merchant message flagged as hostile/off-topic — replying calmly and " \
                               "steering back to the original purpose. " + result.get("rationale", "")
        if result["action"] == "send":
            state.add_turn("vera", result["body"])
        return result

    # 5. Ended conversations don't get reopened by a nudge — but a fresh reply should still be handled.
    if state.bot_turn_count() >= MAX_TURNS:
        state.ended = True
        return {"action": "end", "rationale": "Reached max turn depth for this conversation window."}

    # 6. Default path — a normal, engaged reply.
    result = _llm_reply(state, merchant_message, deadline=deadline)
    if result["action"] == "send":
        state.add_turn("vera", result["body"])
    return result