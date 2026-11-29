"""Train, save, load, and use the Fake News classification model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

from .dataset import load_dataset
from .preprocessing import clean_text

_MODEL_DIR = Path(__file__).resolve().parent / "saved_model"
_MODEL_PATH = _MODEL_DIR / "fake_news_pipeline.joblib"


def _build_pipeline(n_samples: int) -> Pipeline:
    """Create an sklearn Pipeline: TF-IDF → Logistic Regression.

    Parameters are scaled based on dataset size for best results on both
    the small built-in set and large Kaggle corpora.
    """
    is_large = n_samples > 500

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50_000 if is_large else 10_000,
                    ngram_range=(1, 2),
                    min_df=2 if is_large else 1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train(verbose: bool = True) -> dict:
    """Train the model on the best available dataset, persist it, and return
    performance metrics.

    Returns
    -------
    dict  with keys:
        ``accuracy``  – mean cross-validation accuracy
        ``std``       – standard deviation of CV accuracy
        ``n_samples`` – number of training samples used
        ``model_path``– path where the model was saved
    """
    df = load_dataset()
    X_raw = df["text"].tolist()
    y = df["label"].values

    if verbose:
        print(f"🔄 Preprocessing {len(X_raw):,} samples …")

    # Preprocess
    X_clean = [clean_text(str(t)) for t in X_raw]

    pipeline = _build_pipeline(len(X_raw))

    # Cross-validation — adapt folds to dataset size
    n_splits = min(5, max(2, len(y) // 10))
    if verbose:
        print(f"📊 Running {n_splits}-fold stratified cross-validation …")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_clean, y, cv=cv, scoring="accuracy")

    # Train on full data and save
    if verbose:
        print("🏋️ Training on full dataset …")
    pipeline.fit(X_clean, y)
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, _MODEL_PATH)

    metrics = {
        "accuracy": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "n_samples": len(X_raw),
        "model_path": str(_MODEL_PATH),
    }
    if verbose:
        print(f"✅ Model trained  —  CV accuracy: {metrics['accuracy']:.2%} "
              f"(±{metrics['std']:.2%})  on {metrics['n_samples']:,} samples")
        print(f"   Saved to: {metrics['model_path']}")
    return metrics


def load_model() -> Pipeline:
    """Load a previously trained model.  Trains one if none exists."""
    if not _MODEL_PATH.exists():
        print("⚠️  No saved model found — training now …")
        train()
    return joblib.load(_MODEL_PATH)


def predict(text: str, pipeline: Pipeline | None = None) -> dict:
    """Analyse a single piece of text and return a credibility verdict.

    Returns
    -------
    dict  with keys:
        ``label``       – ``"FAKE"`` or ``"REAL"``
        ``confidence``  – probability (0-1) assigned to the predicted class
        ``fake_prob``   – probability the text is fake
        ``real_prob``   – probability the text is real
    """
    if pipeline is None:
        pipeline = load_model()

    cleaned = clean_text(text)
    proba = pipeline.predict_proba([cleaned])[0]
    pred = int(pipeline.predict([cleaned])[0])

    return {
        "label": "FAKE" if pred == 1 else "REAL",
        "confidence": float(max(proba)),
        "fake_prob": float(proba[1]),
        "real_prob": float(proba[0]),
    }
