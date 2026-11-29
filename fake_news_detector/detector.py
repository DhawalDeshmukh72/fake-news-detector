"""High-level Fake News Detector API — LLM-first with local ML fallback.

Flow
----
1. Try the Gemini LLM API for a rich, reasoning-backed verdict.
2. If the API is unavailable (no key, no internet, error), fall back
   to the local TF-IDF + Logistic Regression model.
Both paths are augmented with heuristic feature analysis.
"""

from __future__ import annotations

from .features import analyse_features
from .llm_checker import LLMUnavailableError, check_with_llm
from .model import load_model, predict


class FakeNewsDetector:
    """All-in-one detector: LLM → local ML fallback → heuristic overlay."""

    def __init__(self) -> None:
        self._pipeline = load_model()

    # ── Public API ──────────────────────────────────────────────────────────

    def analyse(self, text: str, force_local: bool = False) -> dict:
        """Analyse *text* and return a combined credibility report.

        Parameters
        ----------
        text : str
            The headline or article text to inspect.
        force_local : bool, optional
            Skip the LLM API and use the local ML model directly.

        Returns
        -------
        dict with keys:
            input_text  – the original text
            method      – ``"llm"`` or ``"local_ml"``
            prediction  – dict with label, confidence, etc.
            features    – dict from heuristic analysis
            verdict     – human-readable summary string
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        text = text.strip()
        heuristics = analyse_features(text)

        # ── 1. Try LLM first (unless force_local is True) ──────────────────
        if not force_local:
            try:
                llm_result = check_with_llm(text)
                conf = llm_result["confidence"]
                label = llm_result["label"]
                prediction = {
                    "label": label,
                    "confidence": conf,
                    "fake_prob": conf if label == "FAKE" else round(1.0 - conf, 4),
                    "real_prob": conf if label == "REAL" else round(1.0 - conf, 4),
                    "reasoning": llm_result["reasoning"],
                    "red_flags": llm_result["red_flags"],
                    "web_sources": llm_result.get("web_sources", []),
                    "model": llm_result.get("model", "gemini"),
                }
                method = "llm"
                verdict = self._build_verdict(prediction, heuristics, method)
                return {
                    "input_text": text,
                    "method": method,
                    "prediction": prediction,
                    "features": heuristics,
                    "verdict": verdict,
                }
            except LLMUnavailableError as exc:
                fallback_reason = f"LLM unavailable ({exc}). Used local ML model."
        else:
            fallback_reason = "Local ML model forced by user."

        # ── 2. Fall back to local ML model ─────────────────────────────────
        prediction = predict(text, self._pipeline)
        prediction["reasoning"] = fallback_reason
        prediction["red_flags"] = []
        prediction["web_sources"] = []
        prediction["model"] = "tfidf-logistic-regression"
        method = "local_ml"

        verdict = self._build_verdict(prediction, heuristics, method)

        return {
            "input_text": text,
            "method": method,
            "prediction": prediction,
            "features": heuristics,
            "verdict": verdict,
        }

    # ── Internals ───────────────────────────────────────────────────────────

    @staticmethod
    def _build_verdict(pred: dict, heur: dict, method: str) -> str:
        label = pred["label"]
        conf = pred["confidence"]

        if label == "FAKE" and conf >= 0.75:
            level = "⛔ HIGH RISK"
        elif label == "FAKE":
            level = "⚠️  SUSPICIOUS"
        elif heur["risk_score"] >= 0.4:
            level = "⚠️  CAUTION — heuristic signals suggest potential issues"
        else:
            level = "✅ LIKELY CREDIBLE"

        model_name = pred.get("model", "")
        if method == "llm":
            source = f"🤖 Gemini LLM ({model_name})" if model_name else "🤖 Gemini LLM"
        else:
            source = "📊 Local ML model"

        parts = [f"{level}  (confidence: {conf:.0%}, source: {source})"]

        # LLM reasoning
        reasoning = pred.get("reasoning")
        if reasoning:
            parts.append(f"💬 {reasoning}")

        # LLM red flags
        red_flags = pred.get("red_flags", [])
        if red_flags:
            parts.append("🚩 Red flags:")
            parts.extend(f"  • {f}" for f in red_flags)

        # Heuristic warnings
        if heur["credibility_warnings"]:
            parts.append("⚠️  Heuristic warnings:")
            parts.extend(f"  • {w}" for w in heur["credibility_warnings"])

        return "\n".join(parts)
