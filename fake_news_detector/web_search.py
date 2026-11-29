"""Lightweight live web-news search helper (zero external dependencies).

Queries Google News RSS to fetch recent corroborating headlines so the
LLM can verify breaking or post-cutoff news (e.g. recent product launches
or current events).  Silently returns an empty list when offline.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from urllib import parse as urllib_parse
from urllib import request as urllib_request
from urllib.error import URLError

_RSS_URL = "https://news.google.com/rss/search"
_TIMEOUT_SECONDS = 5


def _build_query(text: str, max_words: int = 12) -> str:
    """Distill a long headline or article into a clean search query."""
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text)
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    words = cleaned.split()
    return " ".join(words[:max_words])


def search_news(text: str, max_results: int = 5) -> list[dict]:
    """Search Google News RSS for articles matching *text*.

    Returns a list of dicts with keys ``title``, ``source``, ``published``,
    and ``link``.  Returns ``[]`` on any network or parse failure.
    """
    query = _build_query(text)
    if not query:
        return []

    params = urllib_parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    )
    url = f"{_RSS_URL}?{params}"
    req = urllib_request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; FakeNewsDetector/1.0)"},
    )

    try:
        with urllib_request.urlopen(req, timeout=_TIMEOUT_SECONDS) as resp:
            xml_bytes = resp.read()
    except (URLError, TimeoutError, OSError):
        return []

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    results: list[dict] = []
    for item in root.findall(".//item")[:max_results]:
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None else ""
        published = (item.findtext("pubDate") or "").strip()
        link = (item.findtext("link") or "").strip()
        results.append(
            {
                "title": title,
                "source": source,
                "published": published,
                "link": link,
            }
        )
    return results
