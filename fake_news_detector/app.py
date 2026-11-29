"""Flask web application for the Fake News Detector."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .detector import FakeNewsDetector
from .llm_checker import is_available as is_llm_available

app = Flask(__name__, template_folder="../templates")
detector = FakeNewsDetector()


@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    """Return service status and whether an LLM API key is configured."""
    return jsonify({"status": "ok", "llm_configured": is_llm_available()})


@app.route("/api/analyse", methods=["POST"])
def api_analyse():
    """JSON API endpoint — accepts ``{"text": "..."}``."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400

    raw_text = data.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return jsonify({"error": "No text provided"}), 400

    result = detector.analyse(raw_text.strip())
    return jsonify(result)


def run_app(host: str = "127.0.0.1", port: int = 5000, debug: bool = True):
    """Launch the Flask development server."""
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run_app()
