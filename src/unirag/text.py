from __future__ import annotations

import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "may", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which", "who", "with",
}


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS]
    return tokens


def token_counts(text: str) -> Counter[str]:
    return Counter(tokenize(text))


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def normalized(text: str) -> str:
    return " ".join(tokenize(text, remove_stopwords=False))


def token_f1(prediction: str | None, gold: str | None) -> float:
    if not prediction or not gold:
        return float(prediction == gold)
    predicted = Counter(tokenize(prediction, remove_stopwords=False))
    expected = Counter(tokenize(gold, remove_stopwords=False))
    overlap = sum((predicted & expected).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)

