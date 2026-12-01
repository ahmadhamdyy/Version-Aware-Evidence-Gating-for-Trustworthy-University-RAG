from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Iterable, TypeVar

from .models import BenchmarkCase, Document

T = TypeVar("T")


def _read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{number}: {exc}") from exc
    return rows


def _construct(cls: type[T], row: dict) -> T:
    known = {item.name for item in fields(cls)}
    unknown = set(row) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    for name in ("gold_document_ids", "withheld_document_ids", "injected_document_ids",
                 "current_document_ids", "gold_value", "aliases"):
        if name in row:
            row[name] = tuple(row[name])
    return cls(**row)


def load_documents(path: str | Path) -> list[Document]:
    documents = [_construct(Document, row) for row in _read_jsonl(path)]
    ids = [document.id for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Document IDs must be unique")
    return documents


def load_benchmark(path: str | Path) -> list[BenchmarkCase]:
    cases = [_construct(BenchmarkCase, row) for row in _read_jsonl(path)]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark case IDs must be unique")
    return cases


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

