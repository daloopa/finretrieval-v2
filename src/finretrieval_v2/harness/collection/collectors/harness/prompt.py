"""The single system prompt every model receives, plus harness version."""

import hashlib
from datetime import date

# Bump on ANY change to the loop, prompt, tool schemas or search config
# 1.1.0: prompt caching on every provider, in-band "Error: " tool-error marking, MCP output
#        cap, Tavily retries, prompt date fixed per question
# 1.2.0: optional --search-backend openai (fixed OpenAI search model behind web_search AND
#        web_fetch, no Tavily); search-backend provenance, tool_cost_usd includes per-call
#        tool cost_usd
# 1.3.0: search-backend review fixes (blocklist withholding, no-search / not-opened errors,
#        pinned sub-request, search-action-only fee) and robustness fixes (context-overflow
#        400s -> context_window, malformed OpenRouter turns -> retryable, invalid JSON tool
#        arguments -> tool error, leaked cancellations and dying MCP transports -> error rows)
# 1.4.0: final-turn nudge (FINAL_TURN_MESSAGE with tool calls disabled on the last allowed
#        request) and MCP session-setup retries
# 1.5.0: direct web_fetch (paged, cached per question) + find_in_page on both backends with a
#        Tavily / proxy fallback, MAX_TURNS 30, deep-retrieval OpenAI search proxy
# 1.6.0: medium effort for every model, hardened blocklist + SSRF-guarded direct fetch rules,
#        paid-attempt retry cap, OpenAI cache-write pricing and per-item search fee
HARNESS_VERSION = "1.6.0"
MAX_TURNS = 30  # model requests per question; the 30th carries the final-turn nudge

SYSTEM_PROMPT_TEMPLATE = """You are a financial research assistant. Today's date is {today}.

Answer the user's question about company financials. Use the available tools to find the figure \
and verify it against a reliable source before answering. Finish with a clear final answer that \
states the value with its units, currency and reporting period, and cite the sources you used."""


# Sent with the tool results on the LAST allowed request (tool calls disabled there), so a
# model still gathering data at the turn cap gets one chance to answer. Identical for all.
FINAL_TURN_MESSAGE = (
    "Turn limit reached. Do not call any more tools. Give your final answer now, using the "
    "information you already have."
)


def final_turn_message_hash() -> str:
    """Short hash of FINAL_TURN_MESSAGE (for provenance)."""
    return hashlib.sha256(FINAL_TURN_MESSAGE.encode()).hexdigest()[:12]


def build_system_prompt(today: date | None = None) -> str:
    """Render the system prompt for today's date."""
    return SYSTEM_PROMPT_TEMPLATE.format(today=(today or date.today()).isoformat())


def prompt_hash() -> str:
    """Short, date-independent hash of the prompt template (for provenance)."""
    return hashlib.sha256(SYSTEM_PROMPT_TEMPLATE.encode()).hexdigest()[:12]
