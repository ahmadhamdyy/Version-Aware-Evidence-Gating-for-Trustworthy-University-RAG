from __future__ import annotations

import re

from .gate import FACT_RE
from .models import RetrievalResult
from .text import sentences, tokenize


class ExtractiveGenerator:
    """Deterministic shared generator used across all experimental systems."""

    @staticmethod
    def _sentence_score(question: str, sentence: str) -> float:
        query = set(tokenize(question))
        candidate = set(tokenize(sentence))
        if not query:
            return 0.0
        overlap = len(query & candidate) / len(query)
        fact_bonus = 0.25 if FACT_RE.search(sentence) else 0.0
        return overlap + fact_bonus

    def generate(self, question: str, results: list[RetrievalResult],
                 allowed_ids: tuple[str, ...] | None = None) -> tuple[str | None, tuple[str, ...]]:
        permitted = set(allowed_ids) if allowed_ids is not None else None
        options: list[tuple[float, int, str, str]] = []
        for result in results:
            if permitted is not None and result.document.id not in permitted:
                continue
            for sentence in sentences(result.document.text):
                options.append((self._sentence_score(question, sentence), -result.rank,
                                sentence, result.document.id))
        if not options:
            return None, ()
        _, _, answer, document_id = max(options)
        answer = FACT_RE.sub("", answer).strip()
        answer = re.sub(r"\s+", " ", answer)
        return answer, (document_id,)

