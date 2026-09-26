# Vera-rebuild bot — submission

## Approach

The bot is a small FastAPI service (`bot.py`) exposing the 5 required endpoints. It splits
composition into two layers:

1. **`composer.py`** — the first-touch / tick-driven composer. Builds one prompt from all
   four context layers (category, merchant, trigger, optional customer), instructs the LLM
   to obey the challenge's hard rules (specificity, category voice, single CTA, no
   fabrication, language match, anti-repetition), and validates the JSON that comes back
   before it's ever queued as an action.
2. **`conversation_handlers.py`** — the multi-turn layer used by `/v1/reply`. Before
   involving the LLM at all, a fast rules pass handles the three cases the brief calls out
   explicitly:
   - **Auto-reply detection** — known canned WhatsApp Business phrasing, or the same
     merchant text repeating verbatim, triggers one human hand-off attempt; a second
     sighting exits the conversation gracefully rather than burning further turns.
   - **Intent transition** — explicit commitment language ("let's do it", "sign me up")
     routes straight to the LLM with an instruction to take action immediately, never
     re-ask a qualifying question.
   - **Graceful exit** — explicit "not interested" / "stop" ends the conversation
     immediately; a turn-depth cap (5) also forces an end so no conversation runs forever.
   Everything else falls through to a normal LLM-composed reply, using the full transcript
   as context.

State (contexts + conversations) lives in memory, keyed exactly as the harness describes
(`(scope, context_id) -> {version, payload}`), which is sufficient since the bot must not
restart mid-test. `/v1/context` is idempotent on `(context_id, version)` and rejects stale
downgrades with `409`-equivalent `{"accepted": false, "reason": "stale_version"}`.

`llm_client.py` is a ~100-line provider-agnostic shim (Anthropic / OpenAI / a `mock` mode
with no network calls) so the rest of the code has zero provider-specific branches — swap
`LLM_PROVIDER` and nothing else changes.

## Trade-offs

- **Rules-first, LLM-second for conversation control.** Auto-reply/intent/exit detection is
  regex-based rather than LLM-judged. This is faster, free, deterministic, and — per the
  brief's own hint ("same message verbatim 3+ times = auto-reply") — matches how the judge
  itself seems to define the signal. The cost is that novel canned-reply phrasing not in the
  pattern list won't be caught on sight (it will still be caught once it repeats verbatim).
- **Composition failures degrade to "send nothing," not an error.** If the LLM call fails or
  returns unparseable JSON, `compose()` returns an empty body, and `/v1/tick` simply omits
  that action. This trades a small amount of missed engagement for guaranteed spec
  compliance (no malformed JSON, no 5xx, no timeout risk from retry loops).
- **Anti-repetition is checked both ways.** `composer.already_sent()` checks the *merchant's*
  `conversation_history` before sending, and `bot.py` also appends every sent body back into
  that same in-memory history immediately, so a same-tick or next-tick duplicate is caught
  even though the judge is the actual source of truth for history.
- **No retrieval layer.** With only 5 categories and a handful of digest items each, the full
  category context fits comfortably in one prompt — retrieval would add complexity without
  clear benefit at this dataset size. Would revisit if `digest`/`patient_content_library`
  grew significantly.

## What additional context would have helped most

- A **canonical list of canned auto-reply strings per locale/language**, since "Thank you for
  contacting us" style phrasing varies a lot by business and by language, and a wrong-guess
  costs a real merchant turn.
- **Explicit send-time budgeting per tick** (e.g., "assume ~N merchants become due per tick")
  would help size batching/caching strategy for the LLM calls rather than guessing.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in LLM_PROVIDER / LLM_API_KEY
export $(cat .env | xargs)
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Generate `submission.jsonl` from the 30 canonical test pairs directly (no server needed):

```bash
python generate_submission.py --dataset ./dataset --out submission.jsonl
```

Self-test against the provided harness:

```bash
export BOT_URL=http://localhost:8080
python judge_simulator.py   # from the original challenge pack
```

Deploy anywhere that gives a public HTTPS URL (Render / Railway / Fly.io / ngrok), confirm
`GET /v1/healthz` and `GET /v1/metadata` respond, then submit the URL.
