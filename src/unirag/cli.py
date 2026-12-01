from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import date
from importlib.metadata import version
from pathlib import Path

import yaml

from .evaluation import (grouped_metrics, matched_coverage, paired_bootstrap, risk_coverage_curve,
                         score_answer, write_results)
from .ingestion import ingest_manifest
from .io import load_benchmark, load_documents, write_jsonl
from .models import BenchmarkCase
from .pipeline import RAGPipeline, SYSTEMS, get_system


DEFAULT_SYSTEMS = ["bm25_standard", "dense_standard", "hybrid_standard",
                   "hybrid_confidence", "hybrid_gate"]


def command_validate(args) -> int:
    documents = load_documents(args.documents)
    cases = load_benchmark(args.benchmark)
    document_ids = {document.id for document in documents}
    controlled = {document.id for document in documents if document.controlled}
    errors = []
    for case in cases:
        referenced = set(case.gold_document_ids + case.current_document_ids +
                         case.withheld_document_ids + case.injected_document_ids)
        if missing := referenced - document_ids:
            errors.append(f"{case.id}: unknown documents {sorted(missing)}")
        if case.evidence_state == "answerable" and (
            not case.gold_answer or not case.gold_document_ids
            or set(case.gold_document_ids) & (controlled | set(case.withheld_document_ids))
        ):
            errors.append(f"{case.id}: answerable case lacks an available genuine gold source or answer")
        if set(case.injected_document_ids) - controlled:
            errors.append(f"{case.id}: injects an uncontrolled document")
    if errors:
        print("\n".join(errors))
        return 1
    counts = {state: sum(case.evidence_state == state for case in cases)
              for state in ("answerable", "stale", "insufficient", "conflicting")}
    print(json.dumps({"documents": len(documents), "cases": len(cases), "states": counts}, indent=2))
    return 0


def command_demo(args) -> int:
    documents = load_documents(args.documents)
    term = args.term or (None if args.as_of else "Fall 2026")
    case = BenchmarkCase("interactive", args.question, term, None, (), "answerable", "clean",
                         as_of=args.as_of.isoformat() if args.as_of else None)
    answer = RAGPipeline(documents, get_system(args.system), args.seed).answer(case)
    print(json.dumps(answer.to_dict(), indent=2))
    return 0


def command_evaluate(args) -> int:
    documents = load_documents(args.documents)
    cases = load_benchmark(args.benchmark)
    settings = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    systems = args.systems or [*settings.get("systems", DEFAULT_SYSTEMS), *settings.get("ablations", [])]
    seed = args.seed if args.seed is not None else settings.get("seed", 42)
    bootstrap_samples = settings.get("bootstrap_samples", 2000)
    all_answers = []
    all_rows = []
    metrics = {}
    curves = {}
    rows_by_system = {}
    configurations = {}
    started = time.perf_counter()
    for name in systems:
        config = get_system(name)
        config = replace(config, top_k=settings.get("top_k", config.top_k),
                         confidence_threshold=settings.get("confidence_threshold", config.confidence_threshold))
        configurations[name] = asdict(config)
        pipeline = RAGPipeline(documents, config, seed)
        answers = [pipeline.answer(case) for case in cases]
        rows = [score_answer(case, answer) for case, answer in zip(cases, answers)]
        all_answers.extend(answers)
        all_rows.extend(rows)
        rows_by_system[name] = rows
        metrics[name] = grouped_metrics(rows)
        curves[name] = risk_coverage_curve(rows)
        summary = metrics[name]["overall"]
        print(f"{name}: accuracy={summary['accuracy']:.3f} coverage={summary['coverage']:.3f} "
              f"selective_risk={summary['selective_risk']:.3f}")
    comparisons = {}
    primary = ("hybrid_standard", "hybrid_confidence", "hybrid_gate")
    if "hybrid_gate" in rows_by_system:
        for baseline in (name for name in rows_by_system if name != "hybrid_gate"):
            comparisons[f"hybrid_gate_minus_{baseline}"] = paired_bootstrap(
                rows_by_system["hybrid_gate"], rows_by_system[baseline], samples=bootstrap_samples, seed=seed)
    matched = {}
    if all(name in rows_by_system for name in primary):
        for split in ("overall", "clean", "stress"):
            matched[split] = matched_coverage({name: [row for row in rows_by_system[name]
                                                      if split == "overall" or row.split == split]
                                               for name in primary})
    run_metadata = {
        "seed": seed, "configs": configurations, "bootstrap_samples": bootstrap_samples,
        "bootstrap_unit": "policy topic", "generator": "deterministic lexical extractive passage selection",
        "software": {"python": platform.python_version(),
                     **{name: version(name) for name in ("numpy", "scikit-learn", "PyYAML")}},
        "compute": {"platform": platform.platform(), "machine": platform.machine(),
                    "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                    "accelerator": "none", "inference_service": None, "service_cost_usd": 0,
                    "elapsed_seconds": round(time.perf_counter() - started, 3)},
        "inputs": {name: {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                   for name, path in (("documents", args.documents), ("benchmark", args.benchmark))},
        "python_executable": Path(sys.executable).name,
    }
    write_results(args.output, all_answers, all_rows, metrics, curves, comparisons, matched, run_metadata)
    print(f"Results written to {args.output}")
    return 0


def command_ingest(args) -> int:
    documents = ingest_manifest(args.manifest)
    write_jsonl(args.output, (asdict(document) for document in documents))
    print(f"Wrote {len(documents)} chunks to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="unirag", description=__doc__)
    parser.set_defaults(func=None)
    subparsers = parser.add_subparsers(dest="command")

    validate = subparsers.add_parser("validate", help="validate corpus and benchmark links")
    validate.add_argument("--documents", default="data/documents.jsonl")
    validate.add_argument("--benchmark", default="data/benchmark.jsonl")
    validate.set_defaults(func=command_validate)

    demo = subparsers.add_parser("demo", help="answer one question")
    demo.add_argument("question")
    demo.add_argument("--term", help="academic term (default Fall 2026 if --as-of is omitted)")
    demo.add_argument("--as-of", type=date.fromisoformat, help="policy applicability date (YYYY-MM-DD)")
    demo.add_argument("--system", choices=sorted(SYSTEMS), default="hybrid_gate")
    demo.add_argument("--documents", default="data/documents.jsonl")
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=command_demo)

    evaluate = subparsers.add_parser("evaluate", help="run benchmark systems")
    evaluate.add_argument("--documents", default="data/documents.jsonl")
    evaluate.add_argument("--benchmark", default="data/benchmark.jsonl")
    evaluate.add_argument("--output", default="results/latest")
    evaluate.add_argument("--systems", nargs="+", choices=sorted(SYSTEMS))
    evaluate.add_argument("--seed", type=int)
    evaluate.add_argument("--config", help="YAML experiment configuration")
    evaluate.set_defaults(func=command_evaluate)

    ingest = subparsers.add_parser("ingest", help="fetch and chunk public sources from YAML")
    ingest.add_argument("manifest")
    ingest.add_argument("--output", default="data/official_documents.jsonl")
    ingest.set_defaults(func=command_ingest)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.func is None:
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

