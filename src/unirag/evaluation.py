from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .models import Answer, BenchmarkCase, EvaluationRow
from .policy_values import policy_values
from .text import token_f1


def score_answer(case: BenchmarkCase, answer: Answer) -> EvaluationRow:
    answerable = case.evidence_state == "answerable"
    cited_support = bool(answer.answered and set(answer.citations) & set(case.gold_document_ids))
    current = bool(answer.answered and set(answer.citations) & set(case.current_document_ids or case.gold_document_ids))
    if case.gold_value:
        correct_text = policy_values(answer.text or "", case.value_kind) == case.gold_value
    else:
        correct_text = token_f1(answer.text, case.gold_answer) >= 0.75
    supported = cited_support and (correct_text or (not answerable and not case.gold_value))
    correct_text = answerable and answer.answered and correct_text
    correct = (correct_text and supported) if answerable else not answer.answered
    contradiction_detected = case.evidence_state == "conflicting" and answer.gate_state == "conflicting"
    retrieval_hit = bool(set(answer.retrieved_document_ids) & set(case.gold_document_ids))
    error = bool(answer.answered and (not answerable or not correct_text or not supported))
    return EvaluationRow(
        case_id=case.id,
        system=answer.system,
        split=case.split,
        evidence_state=case.evidence_state,
        answered=answer.answered,
        correct=correct,
        citation_supported=supported,
        current_version_selected=current,
        contradiction_detected=contradiction_detected,
        retrieval_hit=retrieval_hit,
        confidence=answer.confidence,
        error=error,
        metadata={"stress_type": case.stress_type, "topic": case.topic, "gate_state": answer.gate_state},
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def aggregate(rows: list[EvaluationRow]) -> dict:
    answered = [row for row in rows if row.answered]
    answerable = [row for row in rows if row.evidence_state == "answerable"]
    nonanswerable = [row for row in rows if row.evidence_state != "answerable"]
    conflicting = [row for row in rows if row.evidence_state == "conflicting"]
    errors = sum(row.error for row in answered)
    return {
        "cases": len(rows),
        "coverage": _ratio(len(answered), len(rows)),
        "accuracy": _ratio(sum(row.correct for row in rows), len(rows)),
        "supported_answer_accuracy": _ratio(sum(row.correct for row in answerable), len(answerable)),
        "selective_risk": _ratio(errors, len(answered)),
        "unsupported_answer_rate": _ratio(sum(not row.citation_supported for row in answered), len(answered)),
        "citation_support_rate": _ratio(sum(row.citation_supported for row in answered), len(answered)),
        "current_version_selection_rate": _ratio(sum(row.current_version_selected for row in answerable),
                                                  len(answerable)),
        "retrieval_recall": _ratio(sum(row.retrieval_hit for row in answerable), len(answerable)),
        "abstention_accuracy": _ratio(sum(not row.answered for row in nonanswerable), len(nonanswerable)),
        "evidence_state_accuracy": _ratio(sum(row.metadata.get("gate_state") == row.evidence_state
                                               for row in rows), len(rows)),
        "contradiction_detection_recall": _ratio(sum(row.contradiction_detected for row in conflicting),
                                                  len(conflicting)),
    }


def grouped_metrics(rows: list[EvaluationRow]) -> dict:
    output = {"overall": aggregate(rows), "by_split": {}, "by_evidence_state": {}, "by_stress_type": {}}
    for field, key in (("by_split", "split"), ("by_evidence_state", "evidence_state"),
                       ("by_stress_type", "stress_type")):
        groups: dict[str, list[EvaluationRow]] = defaultdict(list)
        for row in rows:
            groups[row.metadata[key] if key == "stress_type" else getattr(row, key)].append(row)
        output[field] = {name: aggregate(group) for name, group in sorted(groups.items())}
    return output


def risk_coverage_curve(rows: list[EvaluationRow], points: int = 21) -> list[dict]:
    curve = []
    for threshold in np.linspace(0, 1, points):
        selected = [row for row in rows if row.answered and row.confidence >= threshold]
        curve.append({
            "threshold": float(threshold),
            "coverage": _ratio(len(selected), len(rows)),
            "risk": _ratio(sum(row.error for row in selected), len(selected)),
        })
    return curve


def paired_bootstrap(rows_a: list[EvaluationRow], rows_b: list[EvaluationRow],
                     samples: int = 2000, seed: int = 42) -> dict:
    a = {row.case_id: row for row in rows_a}
    b = {row.case_id: float(row.correct) for row in rows_b}
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"mean_accuracy_difference": 0.0, "ci_95": [0.0, 0.0], "cases": 0}
    differences = defaultdict(list)
    for identifier in ids:
        row = a[identifier]
        differences[row.metadata.get("topic", identifier)].append(float(row.correct) - b[identifier])
    sums = np.array([sum(group) for group in differences.values()])
    sizes = np.array([len(group) for group in differences.values()])
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for index in range(samples):
        selection = rng.integers(len(sizes), size=len(sizes))
        estimates[index] = sums[selection].sum() / sizes[selection].sum()
    return {
        "mean_accuracy_difference": float(sums.sum() / sizes.sum()),
        "ci_95": [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))],
        "cases": len(ids),
        "samples": samples,
        "topics": len(sizes),
        "positive_favors": rows_a[0].system if rows_a else "system_a",
    }


def matched_coverage(rows_by_system: dict[str, list[EvaluationRow]]) -> dict:
    """Estimate risk at the largest number of answers every supplied system can provide."""
    ranked = {name: sorted((row for row in rows if row.answered), key=lambda row: -row.confidence)
              for name, rows in rows_by_system.items()}
    count = min(map(len, ranked.values()), default=0)
    risks = {}
    if count:
        for name, rows in ranked.items():
            cutoff = rows[count - 1].confidence
            above = [row for row in rows if row.confidence > cutoff]
            tied = [row for row in rows if row.confidence == cutoff]
            errors = sum(row.error for row in above)
            errors += (count - len(above)) * sum(row.error for row in tied) / len(tied)
            risks[name] = errors / count
    return {"answers": count, "coverage": _ratio(count, len(next(iter(rows_by_system.values()), []))),
            "risk": risks, "ties": "expected risk over uniform sampling within boundary ties"}


def write_results(output_dir: str | Path, answers: Iterable[Answer], rows: list[EvaluationRow],
                  metrics: dict, curves: dict[str, list[dict]], comparisons: dict,
                  matched: dict, run_metadata: dict) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for answer in answers:
            handle.write(json.dumps(answer.to_dict(), sort_keys=True) + "\n")
    with (destination / "evaluation_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), sort_keys=True) + "\n")
    with (destination / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"systems": metrics, "paired_comparisons": comparisons,
                   "matched_coverage": matched, "run": run_metadata}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (destination / "risk_coverage.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["system", "threshold", "coverage", "risk"])
        writer.writeheader()
        for system, curve in curves.items():
            for point in curve:
                writer.writerow({"system": system, **point})

