"""LLM-based news credibility checker using the Gemini API.

Calls Google's Gemini model (``gemini-4-hydrogen`` primary) augmented with
live web-news search results so recent announcements and current events are
accurately verified.  Falls back across secondary Gemini aliases on
transient 503/429/timeout errors, and raises ``LLMUnavailableError`` when
offline or unconfigured so the caller uses the local ML model.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

from .web_search import search_news

# ── Configuration ───────────────────────────────────────────────────────────
_MODEL = "gemini-4-hydrogen"
_MODEL_CANDIDATES: tuple[str, ...] = (
    _MODEL,
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_TIMEOUT_SECONDS = 15


# ── Prompt ──────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a fact-checking expert. Analyse the following news headline or text
and determine whether it is likely REAL or FAKE / misleading.

Respond ONLY with valid JSON (no markdown, no code fences) in this exact field order:
{
  "reasoning": "<2-3 sentence factual analysis before deciding the label>",
  "red_flags": ["<flag1>", "<flag2>", ...],
  "label": "REAL" or "FAKE",
  "confidence": <float 0-1>
}

Rules:
- Today's date is {today}.
- ALWAYS verify specific facts, dates, winners, and attributions inside "reasoning"
  first, then align "label" strictly with your conclusion and "red_flags".
- If live web news search results are provided below, use them to verify recent
  announcements, product launches, or current events. Do NOT assume a recent
  event is FAKE just because it is newer than your pre-training cutoff.
- Classify as FAKE when claims contradict credible evidence, use conspiracy
  tropes, fabricate quotes/studies, or lack support despite implausible claims.
- "confidence" is how confident you are in your label (0.5 = uncertain, 1.0 = certain).
- "red_flags" lists specific concerns (empty list if none).
"""


# ── Public API ──────────────────────────────────────────────────────────────

class LLMUnavailableError(Exception):
    """Raised when the LLM API cannot be reached or returns an error."""


def _get_api_key(override: str | None = None) -> str | None:
    """Resolve API key dynamically so runtime env changes take effect."""
    return (
        override
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )


def _format_news_context(articles: list[dict]) -> str:
    """Format live news RSS results into prompt context."""
    if not articles:
        return "Live web news search: No recent matching articles returned."
    lines = ["Live web news search results:"]
    for art in articles:
        meta = ", ".join(p for p in (art.get("source"), art.get("published")) if p)
        suffix = f" ({meta})" if meta else ""
        lines.append(f"- {art['title']}{suffix}")
    return "\n".join(lines)


def _call_model(model: str, prompt_text: str, key: str) -> dict:
    """Call a single Gemini model endpoint and return parsed JSON verdict."""
    url = f"{_BASE_URL}/{model}:generateContent?key={key}"

    gen_config: dict = {
        "temperature": 0.1,
        "maxOutputTokens": 1536,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "reasoning": {"type": "STRING"},
                "red_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
                "label": {"type": "STRING", "enum": ["REAL", "FAKE"]},
                "confidence": {"type": "NUMBER"},
            },
            "required": ["reasoning", "red_flags", "label", "confidence"],
            "propertyOrdering": ["reasoning", "red_flags", "label", "confidence"],
        },
        "thinkingConfig": {"thinkingBudget": 512},
    }

    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": gen_config,
    }

    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib_request.urlopen(req, timeout=_TIMEOUT_SECONDS) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # Concatenate all non-thought text parts (Gemini may split JSON across parts)
    try:
        parts = data["candidates"][0]["content"]["parts"]
        raw_text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and "text" in part and not part.get("thought")
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected API response from {model}: {exc}") from exc

    if not raw_text.strip():
        raise LLMUnavailableError(f"Empty response from {model}")

    parsed = _parse_llm_response(raw_text)
    parsed["model"] = model
    return parsed


def check_with_llm(
    text: str,
    api_key: str | None = None,
    use_web_search: bool = True,
) -> dict:
    """Send *text* to Gemini (with live web-news context) and return verdict.

    Tries ``gemini-4-hydrogen`` first, falling back through secondary aliases
    on transient HTTP errors (404/429/5xx) or timeouts.

    Raises
    ------
    LLMUnavailableError
        When the API key is missing, the network is down, or all models fail.
    """
    key = _get_api_key(api_key)
    if not key:
        raise LLMUnavailableError(
            "No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY "
            "environment variable."
        )

    articles = search_news(text) if use_web_search else []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    system_prompt = _SYSTEM_PROMPT.replace("{today}", today)
    news_context = _format_news_context(articles)
    prompt_text = (
        f"{system_prompt}\n\n"
        f"{news_context}\n\n"
        f'News text to analyse:\n"{text}"'
    )

    last_error = "Unknown error"
    for model in _MODEL_CANDIDATES:
        try:
            result = _call_model(model, prompt_text, key)
            result["web_sources"] = articles
            return result
        except HTTPError as exc:
            last_error = f"{model}: HTTP {exc.code} {exc.reason}"
            if exc.code in (400, 401, 403):
                raise LLMUnavailableError(f"API error ({last_error})") from exc
            continue
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                last_error = f"{model}: request timed out"
                continue
            raise LLMUnavailableError(f"Network error: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            last_error = f"{model}: {exc}"
            continue
        except LLMUnavailableError as exc:
            last_error = str(exc)
            continue

    raise LLMUnavailableError(f"All Gemini models failed ({last_error})")


def is_available() -> bool:
    """Quick check: is an API key configured?"""
    return bool(_get_api_key())


# ── Internals ───────────────────────────────────────────────────────────────

def _parse_llm_response(raw: str) -> dict:
    """Extract and validate the JSON object from the LLM's response text."""
    if not isinstance(raw, str) or not raw.strip():
        raise LLMUnavailableError("Empty LLM response")

    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")

    result = None
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
            except json.JSONDecodeError:
                result = None

    if not isinstance(result, dict):
        raise LLMUnavailableError(f"Could not parse LLM response as JSON: {raw}")

    label = str(result.get("label", "")).strip().upper()
    if label not in ("REAL", "FAKE"):
        raise LLMUnavailableError(f"Unexpected LLM label: {label!r}")

    try:
        confidence = float(result.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    raw_flags = result.get("red_flags", [])
    if isinstance(raw_flags, str):
        red_flags = [raw_flags] if raw_flags.strip() else []
    elif isinstance(raw_flags, list):
        red_flags = [str(item).strip() for item in raw_flags if str(item).strip()]
    else:
        red_flags = []

    reasoning = result.get("reasoning", "")
    reasoning_str = "" if reasoning is None else str(reasoning).strip()

    # Defensive guard: if a model still emits REAL while its own reasoning
    # explicitly concludes the claim/headline itself is factually incorrect,
    # align the label with the reasoning without false-flipping articles that
    # accurately report someone else's claim is false.
    if label == "REAL" and reasoning_str:
        if re.search(
            r"\b(?:therefore|thus|consequently|overall|hence)\b[^.]*\b(?:is|are)\s+(?:factually\s+)?(?:incorrect|false|fake|fabricated|misleading|untrue)\b"
            r"|\b(?:this|the)\s+(?:claim|statement|headline|article|story)\s+is\s+(?:factually\s+)?(?:incorrect|false|fake|fabricated|misleading|untrue)\b"
            r"|\bfactually\s+incorrect\s*/\s*fake\b",
            reasoning_str,
            re.IGNORECASE,
        ):
            label = "FAKE"

    return {
        "label": label,
        "confidence": confidence,
        "reasoning": reasoning_str,
        "red_flags": red_flags,
    }
