"""Text preprocessing utilities for the Fake News Detector."""

from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()


def _load_nltk_resources() -> set[str]:
    """Ensure required NLTK corpora exist, downloading only if missing."""
    try:
        words = set(stopwords.words("english"))
        _lemmatizer.lemmatize("news")
        return words
    except LookupError:
        for resource in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(resource, quiet=True)
        return set(stopwords.words("english"))


_stop_words = _load_nltk_resources()


def clean_text(text: str) -> str:
    """Lower-case, strip URLs/mentions/hashtags, remove punctuation & digits,
    lemmatize, and drop stop-words."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove mentions & hashtags
    text = re.sub(r"[@#]\w+", " ", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # Remove apostrophes inside contractions so "won't" -> "wont", "it's" -> "its"
    text = re.sub(r"['’]", "", text)
    # Replace remaining non-letter characters (punctuation, digits) with spaces
    # so hyphenated words like "mind-control" split cleanly into "mind control"
    text = re.sub(r"[^a-z\s]", " ", text)
    # Tokenize, lemmatize, drop stop-words
    tokens = [
        _lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in _stop_words and len(word) > 2
    ]
    return " ".join(tokens)
