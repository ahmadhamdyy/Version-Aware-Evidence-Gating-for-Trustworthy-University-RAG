from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .models import GateDecision, RetrievalResult
from .policy_values import policy_values
from .text import tokenize

FACT_RE = re.compile(r"\[FACT:([^=\]]+)=([^\]]+)\]", re.IGNORECASE)
GENERIC_TITLE_TOKENS = {
    "fall", "spring", "summer", "winter", "2025", "2026", "2027", "policy", "official", "deadline",
}


@dataclass(frozen=True)
class GateConfig:
    minimum_query_coverage: float = 0.30
    check_sufficiency: bool = True
    check_version: bool = True
    check_authority: bool = True
    check_conflict: bool = True


class EvidenceGate:
    def __init__(self, config: GateConfig | None = None):
        self.config = config or GateConfig()

    @staticmethod
    def _coverage(question: str, results: list[RetrievalResult]) -> float:
        query = set(tokenize(question))
        if not query:
            return 0.0
        evidence = set()
        for result in results[:3]:
            evidence.update(tokenize(result.document.searchable_text))
        return len(query & evidence) / len(query)

    @staticmethod
    def _facts(results: list[RetrievalResult]) -> dict[str, dict[str, list[RetrievalResult]]]:
        facts: dict[str, dict[str, list[RetrievalResult]]] = defaultdict(lambda: defaultdict(list))
        for result in results:
            for key, value in FACT_RE.findall(result.document.text):
                facts[key.strip().lower()][value.strip().lower()].append(result)
            document = result.document
            if values := policy_values(document.text, document.value_kind):
                facts[document.topic][" / ".join(values)].append(result)
        return facts

    @staticmethod
    def _in_effect(result: RetrievalResult, target_term: str | None, as_of: date | None) -> bool:
        doc = result.document
        if target_term and doc.academic_term and doc.academic_term.casefold() != target_term.casefold():
            return False
        if target_term and not doc.academic_term and as_of is None:
            return False
        if as_of is None:
            return True
        return bool(doc.effective_from and date.fromisoformat(doc.effective_from) <= as_of
                    and (not doc.effective_to or as_of <= date.fromisoformat(doc.effective_to)))

    def decide(self, question: str, results: list[RetrievalResult], target_term: str | None,
               as_of: date | None = None) -> GateDecision:
        if not results:
            return GateDecision(False, "insufficient", 0.0, ("No evidence was retrieved.",))

        question_tokens = set(tokenize(question))
        topical = []
        scoped = defaultdict(int)
        for result in results:
            if result.document.aliases:
                for alias in result.document.aliases:
                    alias_tokens = set(tokenize(alias))
                    if alias_tokens and alias_tokens <= question_tokens:
                        topic = result.document.topic
                        scoped[topic] = max(scoped[topic], len(alias_tokens))
                continue
            topic_tokens = set(tokenize(result.document.topic.replace("_", " ")))
            title_tokens = set(tokenize(result.document.title)) - GENERIC_TITLE_TOKENS
            title_match = len(title_tokens & question_tokens) / max(1, len(title_tokens))
            if topic_tokens & question_tokens or title_match >= 0.6:
                topical.append(result)
        if scoped and self.config.check_sufficiency:
            best = max(scoped.values())
            topics = {topic for topic, score in scoped.items() if score == best}
            if len(topics) > 1:
                return GateDecision(False, "insufficient", 0.0, ("The question matches multiple policy topics.",))
            topical.extend(result for result in results if result.document.topic in topics)
        if not topical and self.config.check_sufficiency:
            return GateDecision(False, "insufficient", 0.0,
                                ("No retrieved source matches the policy topic in the question.",))

        candidates = topical if topical else list(results)
        if not self.config.check_sufficiency and any(item.document.aliases for item in results):
            candidates = list(results)
        coverage = self._coverage(question, candidates)
        reasons: list[str] = [f"Query evidence coverage={coverage:.2f}."]
        if self.config.check_sufficiency and coverage < self.config.minimum_query_coverage:
            reasons.append("Retrieved passages do not cover enough of the question.")
            return GateDecision(False, "insufficient", coverage, tuple(reasons))

        if self.config.check_version and (target_term or as_of):
            requested = " / ".join(filter(None, (target_term, as_of.isoformat() if as_of else None)))
            term_matches = [result for result in candidates if self._in_effect(result, target_term, as_of)]
            if not term_matches:
                reasons.append(f"No retrieved evidence is current for {requested}.")
                return GateDecision(False, "stale", coverage, tuple(reasons))
            candidates = term_matches
            reasons.append(f"Evidence matching {requested} was found.")

        if self.config.check_authority and candidates:
            ranks = [result.document.authority_rank for result in candidates]
            if all(rank is not None for rank in ranks):
                best_rank = min(rank for rank in ranks if rank is not None)
                authoritative = [result for result in candidates if result.document.authority_rank == best_rank]
                candidates = authoritative
                reasons.append(f"Applied source authority rank {best_rank}.")
            else:
                reasons.append("Source precedence is incomplete. Retained all eligible sources.")

        if self.config.check_conflict:
            conflicts = {key: values for key, values in self._facts(candidates).items() if len(values) > 1}
            if conflicts:
                reasons.append("Evidence with unresolved precedence contains conflicting values for: "
                               + ", ".join(sorted(conflicts)))
                return GateDecision(False, "conflicting", min(coverage, 0.49), tuple(reasons),
                                    tuple(result.document.id for result in candidates))

        selected = tuple(result.document.id for result in candidates[:3])
        confidence = min(1.0, 0.55 + 0.45 * coverage)
        reasons.append("Evidence passed the enabled gate checks.")
        return GateDecision(True, "answerable", confidence, tuple(reasons), selected)

