"""Command-line interface for the Fake News Detector."""

from __future__ import annotations

import argparse
import json
import textwrap

from .detector import FakeNewsDetector
from .model import train


def _print_report(result: dict) -> None:
    """Pretty-print an analysis report to stdout."""
    pred = result["prediction"]
    feat = result["features"]
    method = result["method"]

    print("\n" + "=" * 60)
    print("  FAKE NEWS DETECTOR — Analysis Report")
    print("=" * 60)
    print(f"\n📰 Input:  {result['input_text']}")

    source = "🤖 Gemini LLM" if method == "llm" else "📊 Local ML model"
    print(f"\n🔌 Source:       {source}")
    print(f"🏷️  Label:       {pred['label']}")
    print(f"📊 Confidence:  {pred['confidence']:.1%}")
    print(f"   Fake prob:   {pred['fake_prob']:.1%}")
    print(f"   Real prob:   {pred['real_prob']:.1%}")

    # LLM reasoning
    reasoning = pred.get("reasoning")
    if reasoning:
        print(f"\n💬 Reasoning:  {reasoning}")

    # LLM red flags
    red_flags = pred.get("red_flags", [])
    if red_flags:
        print("\n🚩 Red flags:")
        for f in red_flags:
            print(f"   • {f}")

    print(f"\n🔍 Heuristic risk score: {feat['risk_score']}")

    if feat["credibility_warnings"]:
        print("\n⚠️  Heuristic warnings:")
        for w in feat["credibility_warnings"]:
            print(f"   • {w}")

    print(f"\n💡 Verdict:\n{textwrap.indent(result['verdict'], '   ')}")
    print("=" * 60 + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fake-news-detector",
        description="Analyse news headlines and estimate credibility.",
    )
    sub = parser.add_subparsers(dest="command")

    # ── train ───────────────────────────────────────────────────────────────
    sub.add_parser("train", help="Train (or retrain) the classifier model.")

    # ── predict ─────────────────────────────────────────────────────────────
    predict_parser = sub.add_parser(
        "predict", help="Analyse a headline / text."
    )
    predict_parser.add_argument("text", help="The headline or article text.")
    predict_parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="Output raw JSON instead of a formatted report.",
    )
    predict_parser.add_argument(
        "--local", action="store_true",
        help="Force local ML model (skip LLM API).",
    )

    # ── interactive ─────────────────────────────────────────────────────────
    sub.add_parser(
        "interactive", help="Enter an interactive loop to check headlines."
    )

    args = parser.parse_args(argv)

    if args.command == "train":
        train(verbose=True)

    elif args.command == "predict":
        detector = FakeNewsDetector()
        result = detector.analyse(args.text, force_local=args.local)
        if args.as_json:
            print(json.dumps(result, indent=2))
        else:
            _print_report(result)

    elif args.command == "interactive":
        detector = FakeNewsDetector()
        print("\n🔎 Fake News Detector — Interactive Mode")
        print("   Type a headline and press Enter.  Type 'quit' to exit.\n")
        while True:
            try:
                text = input("📰 Enter headline: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not text or text.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            result = detector.analyse(text)
            _print_report(result)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
