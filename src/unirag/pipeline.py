from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date

from .gate import EvidenceGate, GateConfig
from .generation import ExtractiveGenerator
from .models import Answer, BenchmarkCase, Document, GateDecision
from .retrieval import build_retriever
from .text import tokenize


@dataclass(frozen=True)
class SystemConfig:
    name: str
    retriever: str
    policy: str
    top_k: int = 5
    confidence_threshold: float = 0.58
    gate: GateConfig = GateConfig()


SYSTEMS = {
    "bm25_standard": SystemConfig("bm25_standard", "bm25", "standard"),
    "dense_standard": SystemConfig("dense_standard", "dense", "standard"),
    "hybrid_standard": SystemConfig("hybrid_standard", "hybrid", "standard"),
    "hybrid_confidence": SystemConfig("hybrid_confidence", "hybrid", "confidence"),
    "hybrid_gate": SystemConfig("hybrid_gate", "hybrid", "gate"),
    "gate_no_sufficiency": SystemConfig("gate_no_sufficiency", "hybrid", "gate",
                                         gate=GateConfig(check_sufficiency=False)),
    "gate_no_version": SystemConfig("gate_no_version", "hybrid", "gate",
                                     gate=GateConfig(check_version=False)),
    "gate_no_authority": SystemConfig("gate_no_authority", "hybrid", "gate",
                                       gate=GateConfig(check_authority=False)),
    "gate_no_conflict": SystemConfig("gate_no_conflict", "hybrid", "gate",
                                      gate=GateConfig(check_conflict=False)),
}


class RAGPipeline:
    def __init__(self, documents: list[Document], config: SystemConfig, seed: int = 42):
        self.all_documents = documents
        self.config = config
        self.seed = seed
        self.generator = ExtractiveGenerator()
        self._retriever_cache: dict[tuple[str, ...], object] = {}

    def _corpus_for_case(self, case: BenchmarkCase) -> list[Document]:
        withheld = set(case.withheld_document_ids)
        injected = set(case.injected_document_ids)
        return [document for document in self.all_documents
                if document.id not in withheld and (not document.controlled or document.id in injected)]

    @staticmethod
    def _retrieval_confidence(question: str, results) -> float:
        if not results:
            return 0.0
        query = set(tokenize(question))
        evidence = set(tokenize(results[0].document.searchable_text))
        coverage = len(query & evidence) / max(1, len(query))
        margin = results[0].score - (results[1].score if len(results) > 1 else 0)
        margin_component = min(1.0, max(0.0, margin * 10))
        return min(1.0, 0.8 * coverage + 0.2 * margin_component)

    def answer(self, case: BenchmarkCase) -> Answer:
        started = time.perf_counter()
        documents = self._corpus_for_case(case)
        corpus_key = tuple(document.id for document in documents)
        retriever = self._retriever_cache.get(corpus_key)
        if retriever is None:
            retriever = build_retriever(self.config.retriever, documents, self.seed)
            self._retriever_cache[corpus_key] = retriever
        results = retriever.search(case.question, self.config.top_k)
        confidence = self._retrieval_confidence(case.question, results)
        decision = GateDecision(True, "answerable", confidence, ("Standard generation has no evidence gate.",),
                                tuple(result.document.id for result in results))
        allowed_ids = None

        if self.config.policy == "confidence" and confidence < self.config.confidence_threshold:
            decision = GateDecision(False, "insufficient", confidence,
                                    (f"Retrieval confidence {confidence:.2f} is below threshold "
                                     f"{self.config.confidence_threshold:.2f}.",))
        elif self.config.policy == "gate":
            as_of = date.fromisoformat(case.as_of) if case.as_of else None
            decision = EvidenceGate(self.config.gate).decide(case.question, results, case.target_term, as_of)
            confidence = decision.confidence
            allowed_ids = decision.selected_document_ids

        text, citations = (None, ())
        if decision.allow:
            text, citations = self.generator.generate(case.question, results, allowed_ids)
        citation_sources = tuple(
            {"document_id": result.document.id, "url": result.document.url,
             "locator": result.document.source_locator, "version": result.document.version}
            for result in results if result.document.id in citations
        )
        elapsed = (time.perf_counter() - started) * 1000
        return Answer(
            case_id=case.id,
            system=self.config.name,
            text=text,
            citations=citations,
            answered=text is not None,
            confidence=confidence,
            gate_state=decision.state,
            gate_reasons=decision.reasons,
            retrieved_document_ids=tuple(result.document.id for result in results),
            latency_ms=elapsed,
            citation_sources=citation_sources,
        )


def get_system(name: str) -> SystemConfig:
    try:
        return SYSTEMS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown system {name!r}; choose from {', '.join(SYSTEMS)}") from exc

