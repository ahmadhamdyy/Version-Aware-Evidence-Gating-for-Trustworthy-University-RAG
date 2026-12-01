from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .models import Document, RetrievalResult
from .text import tokenize


class BM25Retriever:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(document.searchable_text) for document in documents]
        self.counts = [Counter(tokens) for tokens in self.tokens]
        self.avgdl = sum(map(len, self.tokens)) / max(1, len(self.tokens))
        frequencies: Counter[str] = Counter()
        for counts in self.counts:
            frequencies.update(counts.keys())
        count = len(documents)
        self.idf = {
            token: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in frequencies.items()
        }

    def search(self, query: str, k: int = 5) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        scores: list[float] = []
        for tokens, counts in zip(self.tokens, self.counts):
            score = 0.0
            length_norm = 1 - self.b + self.b * len(tokens) / max(self.avgdl, 1)
            for token in query_tokens:
                frequency = counts[token]
                if frequency:
                    score += self.idf.get(token, 0) * frequency * (self.k1 + 1) / (
                        frequency + self.k1 * length_norm
                    )
            scores.append(score)
        ordering = np.argsort(scores)[::-1][:k]
        return [
            RetrievalResult(self.documents[index], float(scores[index]), rank + 1,
                            lexical_score=float(scores[index]))
            for rank, index in enumerate(ordering) if scores[index] > 0
        ]


class DenseRetriever:
    """Local dense retrieval using latent semantic analysis over TF-IDF.

    This is deterministic and requires no model download, which makes the supplied
    experiment reproducible offline. A sentence-transformer adapter can replace it
    without changing the pipeline interface.
    """

    def __init__(self, documents: list[Document], dimensions: int = 64, seed: int = 42):
        self.documents = documents
        corpus = [document.searchable_text for document in documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        sparse = self.vectorizer.fit_transform(corpus)
        upper = min(sparse.shape) - 1
        self.svd = None
        if upper >= 2:
            self.svd = TruncatedSVD(n_components=min(dimensions, upper), random_state=seed)
            self.matrix = normalize(self.svd.fit_transform(sparse))
        else:
            self.matrix = normalize(sparse).toarray()

    def search(self, query: str, k: int = 5) -> list[RetrievalResult]:
        vector = self.vectorizer.transform([query])
        if self.svd is not None:
            vector = normalize(self.svd.transform(vector))
        else:
            vector = normalize(vector).toarray()
        scores = np.asarray(self.matrix @ vector.T).reshape(-1)
        ordering = np.argsort(scores)[::-1][:k]
        return [
            RetrievalResult(self.documents[index], float(scores[index]), rank + 1,
                            dense_score=float(scores[index]))
            for rank, index in enumerate(ordering) if scores[index] > 0
        ]


class HybridRetriever:
    def __init__(self, documents: list[Document], seed: int = 42, rrf_k: int = 60):
        self.lexical = BM25Retriever(documents)
        self.dense = DenseRetriever(documents, seed=seed)
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5) -> list[RetrievalResult]:
        lexical = self.lexical.search(query, max(k * 3, 10))
        dense = self.dense.search(query, max(k * 3, 10))
        combined: dict[str, dict] = {}
        for result in lexical:
            item = combined.setdefault(result.document.id, {"document": result.document, "score": 0.0,
                                                             "lexical": 0.0, "dense": 0.0})
            item["score"] += 1 / (self.rrf_k + result.rank)
            item["lexical"] = result.score
        for result in dense:
            item = combined.setdefault(result.document.id, {"document": result.document, "score": 0.0,
                                                             "lexical": 0.0, "dense": 0.0})
            item["score"] += 1 / (self.rrf_k + result.rank)
            item["dense"] = result.score
        ordered = sorted(combined.values(), key=lambda item: item["score"], reverse=True)[:k]
        return [
            RetrievalResult(item["document"], item["score"], rank + 1,
                            lexical_score=item["lexical"], dense_score=item["dense"])
            for rank, item in enumerate(ordered)
        ]


def build_retriever(name: str, documents: list[Document], seed: int = 42):
    if name == "bm25":
        return BM25Retriever(documents)
    if name == "dense":
        return DenseRetriever(documents, seed=seed)
    if name == "hybrid":
        return HybridRetriever(documents, seed=seed)
    raise ValueError(f"Unknown retriever: {name}")

