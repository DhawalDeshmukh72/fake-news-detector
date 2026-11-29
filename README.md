# Fake News Detector

An AI-powered **Fake News Detector** built with Python, Google Gemini, live web news grounding, and a local NLP/ML fallback pipeline. It evaluates news headlines or article excerpts and produces a credibility report with reasoning, corroborating news sources, and linguistic risk signals.

## Features

| Capability | Description |
|---|---|
| **LLM Verification (Primary)** | Uses **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) with automatic fallback aliases |
| **Live Web Grounding** | Fetches recent articles via Google News RSS (`web_search.py`) so breaking events are verified accurately |
| **Local ML Fallback** | TF-IDF + Logistic Regression trained on the Kaggle dataset (~89,998 samples) when offline or unconfigured |
| **Heuristic Analysis** | Word-boundary detection of clickbait phrases, emotional wording, excessive caps, and punctuation |
| **Web UI** | Minimal, responsive Flask interface with live engine status, probability bars, and clickable source links |
| **CLI & JSON API** | Single-shot (`--local`, `--json`), interactive CLI modes, and `/api/analyse` + `/api/health` endpoints |

## Project Structure

```
AnshProject/
├── fake_news_detector/
│   ├── __init__.py          # Package metadata
│   ├── __main__.py          # python -m entry point
│   ├── app.py               # Flask web server & JSON API
│   ├── cli.py               # Command-line interface
│   ├── dataset.py           # Kaggle CSV loader + 200 built-in examples
│   ├── detector.py          # Orchestrator: LLM → local ML fallback + heuristics
│   ├── features.py          # Heuristic clickbait & linguistic signal analysis
│   ├── llm_checker.py       # Gemini API integration with web-search grounding
│   ├── model.py             # TF-IDF + Logistic Regression train/save/load/predict
│   ├── preprocessing.py     # NLTK text normalization & lemmatization
│   └── web_search.py        # Google News RSS search helper
├── templates/
│   └── index.html           # Web UI template
├── tests/
│   └── test_detector.py     # Unit and edge-case tests
├── data/                    # Kaggle True.csv / Fake.csv dataset directory
├── download_dataset.py      # Dataset downloader script
├── requirements.txt         # Python dependencies
├── run_web.py               # Quick-start web server launcher
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Gemini API Key (Optional, Recommended)

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

If no key is set or the network is unavailable, the detector automatically falls back to the local ML model.

### 3. Download Dataset & Train Local Model

```bash
python download_dataset.py
python -m fake_news_detector train
```

### 4. Analyse via CLI

```bash
# Primary LLM + live news check
python -m fake_news_detector predict "NASA successfully launches Mars rover mission"

# Force local ML model offline
python -m fake_news_detector predict --local --json "SHOCKING: Secret program exposed!"

# Interactive session
python -m fake_news_detector interactive
```

### 5. Launch the Web UI

```bash
python run_web.py
```

Then open **http://127.0.0.1:5000** in your browser.

## API Usage

### Health Check

```bash
curl http://127.0.0.1:5000/api/health
```

### Analyse Text

```bash
curl -X POST http://127.0.0.1:5000/api/analyse \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists confirm the Earth is actually flat"}'
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```
