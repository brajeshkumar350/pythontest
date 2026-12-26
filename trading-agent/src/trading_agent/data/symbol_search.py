import csv
import hashlib
import io
import math
import re
from difflib import SequenceMatcher

import httpx


_MASTER_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
_CACHE: list[tuple[str, str]] | None = None


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _ngrams(value: str, size: int = 3) -> list[str]:
    normalized = f"^^{_normalize(value)}$$"
    if len(normalized) < size:
        return [normalized]
    return [normalized[i:i + size] for i in range(len(normalized) - size + 1)]


def _embedding(value: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    for gram in _ngrams(value):
        digest = hashlib.blake2b(gram.encode(), digest_size=2).digest()
        index = int.from_bytes(digest, "big") % dimensions
        vector[index] += 1.0
    norm = math.sqrt(sum(item * item for item in vector))
    return [item / norm for item in vector] if norm else vector


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _load_symbol_master() -> list[tuple[str, str]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    candidates: list[tuple[str, str]] = []
    try:
        response = httpx.get(
            _MASTER_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
            follow_redirects=True,
        )
        response.raise_for_status()
        for row in csv.DictReader(io.StringIO(response.text)):
            symbol = (row.get("SYMBOL") or "").strip().upper()
            name = (
                row.get("NAME OF COMPANY")
                or row.get("NAME OF  COMPANY")
                or ""
            ).strip()
            if symbol and name:
                candidates.append((symbol, name))
    except (httpx.HTTPError, csv.Error):
        candidates = []

    _CACHE = candidates
    return candidates


def search_symbols(query: str, limit: int = 8) -> list[dict[str, object]]:
    query = query.strip()
    if not query:
        return []

    master = _load_symbol_master()
    if not master:
        return []

    query_embedding = _embedding(query)
    ranked: list[tuple[float, str, str]] = []
    query_normalized = _normalize(query)
    for symbol, name in master:
        symbol_normalized = _normalize(symbol)
        name_normalized = _normalize(name)
        text_score = max(
            SequenceMatcher(None, query_normalized, symbol_normalized).ratio(),
            SequenceMatcher(None, query_normalized, name_normalized).ratio(),
        )
        if symbol_normalized == query_normalized:
            text_score = 1.0
        embedding_score = max(
            _cosine(query_embedding, _embedding(symbol)),
            _cosine(query_embedding, _embedding(name)),
        )
        prefix_bonus = 0.15 if name_normalized.startswith(query_normalized) or symbol_normalized.startswith(query_normalized) else 0
        score = min(1.0, (0.45 * embedding_score) + (0.40 * text_score) + prefix_bonus)
        ranked.append((score, symbol, name))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [
        {"symbol": symbol, "name": name, "score": round(score, 3)}
        for score, symbol, name in ranked[:limit]
    ]
