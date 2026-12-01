from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


EvidenceState = Literal["answerable", "insufficient", "stale", "conflicting"]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    url: str
    issuing_office: str
    authority_rank: int | None
    published_date: str | None
    effective_from: str | None
    effective_to: str | None = None
    academic_term: str | None = None
    version: str = "1"
    topic: str = "general"
    controlled: bool = False
    aliases: tuple[str, ...] = ()
    value_kind: str | None = None
    source_locator: str | None = None
    source_snapshot: str | None = None
    source_updated_date: str | None = None

    @property
    def searchable_text(self) -> str:
        return f"{self.title} {self.issuing_office} {self.topic} {self.text} {' '.join(self.aliases)}"


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    question: str
    target_term: str | None
    gold_answer: str | None
    gold_document_ids: tuple[str, ...]
    evidence_state: EvidenceState
    split: Literal["clean", "stress"]
    stress_type: str = "none"
    withheld_document_ids: tuple[str, ...] = ()
    injected_document_ids: tuple[str, ...] = ()
    topic: str = "general"
    as_of: str | None = None
    current_document_ids: tuple[str, ...] = ()
    gold_value: tuple[str, ...] = ()
    value_kind: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    document: Document
    score: float
    rank: int
    lexical_score: float = 0.0
    dense_score: float = 0.0


@dataclass(frozen=True)
class GateDecision:
    allow: bool
    state: EvidenceState
    confidence: float
    reasons: tuple[str, ...]
    selected_document_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    case_id: str
    system: str
    text: str | None
    citations: tuple[str, ...]
    answered: bool
    confidence: float
    gate_state: EvidenceState
    gate_reasons: tuple[str, ...] = ()
    retrieved_document_ids: tuple[str, ...] = ()
    latency_ms: float = 0.0
    citation_sources: tuple[dict[str, str | None], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key, item in value.items():
            if isinstance(item, tuple):
                value[key] = list(item)
        return value


@dataclass
class EvaluationRow:
    case_id: str
    system: str
    split: str
    evidence_state: str
    answered: bool
    correct: bool
    citation_supported: bool
    current_version_selected: bool
    contradiction_detected: bool
    retrieval_hit: bool
    confidence: float
    error: bool
    metadata: dict[str, Any] = field(default_factory=dict)

