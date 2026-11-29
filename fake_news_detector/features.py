"""Heuristic feature analysis that complements the ML model.

These rule-based signals help explain *why* a headline looks suspicious
and are surfaced alongside the ML prediction.
"""

from __future__ import annotations

import re

# ── Sensationalist / clickbait markers ──────────────────────────────────────
_CLICKBAIT_PHRASES = [
    "you won't believe",
    "shocking",
    "exposed",
    "breaking",
    "alert",
    "proof",
    "secret",
    "they don't want you to know",
    "what they're hiding",
    "miracle cure",
    "one weird trick",
    "doctors baffled",
    "scientists confirm",
    "leaked",
    "cover up",
    "coverup",
    "big pharma",
    "mainstream media",
    "wake up",
    "share before deleted",
]

# Precompile word-boundary patterns to avoid false positives like "secret" in "secretary"
_CLICKBAIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in _CLICKBAIT_PHRASES
]

# Words / patterns associated with emotional manipulation (non-capturing group
# so findall returns the full matched words instead of truncated stems)
_EMOTIONAL_PATTERNS = re.compile(
    r"\b(?:outrag|horrif|terrif|unbelievable|incredible"
    r"|disgusting|insane|crazy|mind.?blow|jaw.?drop)\w*\b",
    re.IGNORECASE,
)

# Excessive punctuation / capitalisation
_EXCESSIVE_PUNCT = re.compile(r"[!?]{2,}")
_EXCESSIVE_CAPS = re.compile(r"\b[A-Z]{4,}\b")


def analyse_features(text: str) -> dict:
    """Return a dictionary of heuristic credibility signals for *text*.

    Keys
    ----
    clickbait_phrases : list[str]
        Sensationalist phrases found in the text.
    excessive_punctuation : bool
        ``True`` when repeated ``!`` or ``?`` are detected.
    excessive_caps : bool
        ``True`` when multiple ALL-CAPS words appear.
    emotional_language : list[str]
        Emotion-loaded words detected.
    credibility_warnings : list[str]
        Human-readable warning strings summarising the concerns.
    risk_score : float
        Simple 0-1 heuristic risk score (higher → more suspicious).
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    # Clickbait phrases (word-boundary matched)
    found_phrases = [
        phrase for phrase, pat in _CLICKBAIT_PATTERNS if pat.search(text)
    ]

    # Punctuation / caps
    has_excessive_punct = bool(_EXCESSIVE_PUNCT.search(text))
    caps_matches = _EXCESSIVE_CAPS.findall(text)
    has_excessive_caps = len(caps_matches) >= 2

    # Emotional language (unique lower-cased words preserving order)
    emotional_matches = list(
        dict.fromkeys(m.lower() for m in _EMOTIONAL_PATTERNS.findall(text))
    )

    # Warnings
    warnings: list[str] = []
    if found_phrases:
        warnings.append(
            f"Sensationalist language detected: {', '.join(found_phrases)}"
        )
    if has_excessive_punct:
        warnings.append("Excessive punctuation (e.g. '!!!' or '???') found")
    if has_excessive_caps:
        warnings.append("Multiple ALL-CAPS words suggest emotional manipulation")
    if emotional_matches:
        warnings.append(
            f"Emotion-loaded words detected: {', '.join(emotional_matches)}"
        )

    # Simple risk score
    risk = min(
        1.0,
        (len(found_phrases) * 0.15)
        + (0.15 if has_excessive_punct else 0)
        + (0.1 if has_excessive_caps else 0)
        + (len(emotional_matches) * 0.1),
    )

    return {
        "clickbait_phrases": found_phrases,
        "excessive_punctuation": has_excessive_punct,
        "excessive_caps": has_excessive_caps,
        "emotional_language": emotional_matches,
        "credibility_warnings": warnings,
        "risk_score": round(risk, 2),
    }
