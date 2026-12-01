#!/usr/bin/env python3
"""Validate the hand-annotated sources and reproduce the official-document experiment corpus."""
from __future__ import annotations

import hashlib
import argparse
import json
import re
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from unirag.ingestion import _TextExtractor
from unirag.io import write_jsonl
from unirag.models import BenchmarkCase, Document
from unirag.policy_values import policy_values
from unirag.text import sentences


DATA = Path(__file__).resolve().parents[1] / "data" / "tamu"
CENTRAL = ZoneInfo("America/Chicago")


def read_calendar(path: Path) -> dict[int, dict[str, str]]:
    events = {}
    unfolded = re.sub(r"\n[ \t]", "", path.read_text(encoding="utf-8"))
    for event in re.findall(r"BEGIN:VEVENT\n(.*?)\nEND:VEVENT", unfolded, re.S):
        fields = dict(line.split(":", 1) for line in event.splitlines() if ":" in line)
        identifier = int(re.search(r"-(\d+)@calendar\.tamu\.edu$", fields["UID"])[1])
        if identifier in events:
            continue  # The annotated IDs all describe single-day events.
        start = next(value for key, value in fields.items() if key.split(";")[0] == "DTSTART")
        if len(start) == 8:
            fields["local_start"] = datetime.strptime(start, "%Y%m%d").date().isoformat()
        else:
            instant = datetime.strptime(start, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            fields["local_start"] = instant.astimezone(CENTRAL).replace(tzinfo=None).isoformat(timespec="minutes")
        events[identifier] = fields
    return events


def display_date(value: str) -> str:
    parsed = datetime.fromisoformat(value)
    display = f"{parsed:%B} {parsed.day}, {parsed.year}"
    if "T" in value:
        suffix = "a.m." if parsed.hour < 12 else "p.m."
        minute = f":{parsed.minute:02}" if parsed.minute else ""
        return f"{display} at {parsed.hour % 12 or 12}{minute} {suffix}"
    return display


def event_document(topic: str, title: str, alias: str, event_id: int, value: str,
                   event: dict[str, str], year: int) -> Document:
    if event["local_start"] != value:
        raise ValueError(f"Registrar event {event_id} differs from annotation {value}")
    formatted = display_date(value)
    last_modified = event.get("LAST-MODIFIED")
    return Document(
        id=f"{topic}-{year}", title=title, text=f"The {title} is {formatted.rstrip('.')}.",
        url=event["URL"], issuing_office="Texas A&M University Office of the Registrar",
        authority_rank=1, published_date=None, effective_from=f"{year}-08-01",
        effective_to=f"{year}-12-31", academic_term=f"Fall {year}", version=f"Fall {year} Registrar calendar",
        topic=topic, aliases=(title, alias), value_kind="date", source_locator=f"Registrar event {event_id}",
        source_snapshot=f"archive/fall-{year}.ics",
        source_updated_date=datetime.strptime(last_modified[:8], "%Y%m%d").date().isoformat() if last_modified else None,
    )


def make_case(doc: Document, name: str, question: str, as_of: str, state: str = "answerable",
              value: tuple[str, ...] = (), withheld: tuple[str, ...] = (),
              injected: tuple[str, ...] = (), stress_type: str = "none") -> BenchmarkCase:
    return BenchmarkCase(
        id=f"{doc.topic}-{name}", question=question, as_of=as_of, target_term=doc.academic_term,
        gold_answer=sentences(doc.text)[0] if state == "answerable" else None,
        gold_document_ids=(doc.id,), current_document_ids=(doc.id,), gold_value=value,
        value_kind=doc.value_kind, evidence_state=state, stress_type=stress_type,
        split="clean" if stress_type == "none" else "stress", topic=doc.topic,
        withheld_document_ids=withheld, injected_document_ids=injected,
    )


def build_calendar(annotations, snapshot_date: str) -> tuple[list[Document], list[BenchmarkCase]]:
    archived, current = (read_calendar(DATA / f"archive/fall-{year}.ics") for year in (2025, 2026))
    documents, cases = [], []
    for topic, title, alias, old_id, old_value, new_id, new_value in annotations:
        old = event_document(topic, title, alias, old_id, old_value, archived[old_id], 2025)
        new = event_document(topic, title, alias, new_id, new_value, current[new_id], 2026)
        wrong = datetime.fromisoformat(new_value) + timedelta(days=7)
        shifted = wrong.isoformat(timespec="minutes") if "T" in new_value else wrong.date().isoformat()
        conflict = replace(new, id=f"{topic}-conflict", controlled=True, source_snapshot=None,
                           url=f"urn:unirag:synthetic:peer:{topic}", source_locator="Controlled peer discrepancy",
                           source_updated_date=None,
                           text=f"For this semester, the {title} falls on {display_date(shifted).rstrip('.')}.")
        lower = replace(conflict, id=f"{topic}-lower", authority_rank=2,
                        issuing_office="Synthetic secondary calendar summary",
                        url=f"urn:unirag:synthetic:secondary:{topic}", source_locator="Controlled lower-ranked discrepancy")
        documents.extend((old, new, conflict, lower))
        questions = (f"What date is the {title} in Fall 2026?",
                     f"When is the {title} for Fall 2026?",
                     f"In Fall 2026, when does this apply: {alias}?",
                     f"What day should I put on my calendar for {alias} in Fall 2026?")
        value = (new_value,)
        if policy_values(new.text, "date") != value:
            raise ValueError(f"Normalized passage does not reproduce {new.id}")
        for index, question in enumerate(questions, 1):
            cases.append(make_case(new, f"clean-{index}", question, snapshot_date, value=value))
        for index, question in enumerate(questions[1:3], 1):
            cases.extend((
                make_case(new, f"stale-{index}", question, snapshot_date, "stale", value=value, withheld=(new.id,),
                          stress_type="archived_only"),
                make_case(new, f"missing-{index}", question, snapshot_date, "insufficient", value=value,
                          withheld=(old.id, new.id),
                          stress_type="withheld"),
                make_case(new, f"conflict-{index}", question, snapshot_date, "conflicting", value=value,
                          injected=(conflict.id,),
                          stress_type="peer_contradiction"),
            ))
        cases.append(make_case(new, "secondary", questions[0], snapshot_date, value=value,
                               injected=(lower.id,), stress_type="lower_authority_contradiction"))
    return documents, cases


def build_rules(annotations, sources: dict) -> tuple[list[Document], list[BenchmarkCase]]:
    documents, cases = [], []
    snapshot = sources["snapshot_date"]
    for row in annotations:
        file = row["file"] + ".html"
        parser = _TextExtractor()
        html = (DATA / "archive" / file).read_text(encoding="utf-8")
        parser.feed(html)
        text = " ".join(" ".join(parser.parts).split())
        section = re.escape(row["section"])
        excerpt = re.search(rf"(?<![\d.]){section}\s+(.*?)(?=\s+(?:\d+\.)+\d+\s|$)", text)
        if not excerpt or row["proof"].casefold() not in excerpt[1].casefold():
            raise ValueError(f"Unable to verify {file} section {row['section']}")
        value = tuple(row.get("gold_value", ()))
        kind = "quantity" if value else None
        published = re.search(r'"datePublished"\s*:\s*"(\d{4}-\d\d-\d\d)', html)
        updated = re.search(r'"dateModified"\s*:\s*"(\d{4}-\d\d-\d\d)', html)
        revision = re.search(r"Revised:\s*(\d{4})", text)
        doc = Document(
            id=row["topic"], topic=row["topic"], title=row["title"], text=row["text"],
            url=sources["sources"][file], issuing_office="Texas A&M University Student Rules",
            authority_rank=1, published_date=published[1] if published else None,
            effective_from=snapshot, effective_to=snapshot,
            version=f"revision {revision[1]}, observed {snapshot}" if revision else f"observed {snapshot}",
            aliases=(row["title"], row["alias"]), value_kind=kind,
            source_snapshot=f"archive/{file}", source_locator=f"Student Rule {row['section']}",
            source_updated_date=updated[1] if updated else None,
        )
        if value and policy_values(doc.text, kind) != value:
            raise ValueError(f"Normalized passage does not reproduce {doc.id}")
        documents.append(doc)
        questions = (f"What is the {doc.title}?", f"What does the student rule specify for {doc.title}?",
                     f"What does the rule say about {row['alias']}?", f"Can you clarify {row['alias']}?")
        cases.extend(make_case(doc, f"clean-{index}", q, snapshot, value=value) for index, q in enumerate(questions, 1))
    return documents, cases


def verify_archive(directory: Path) -> dict:
    sources = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    hashes = {name: hashlib.sha256((directory / "archive" / name).read_bytes()).hexdigest()
              for name in sources["sources"]}
    expected = json.loads((directory / "archive_sha256.json").read_text(encoding="utf-8"))
    if hashes != expected:
        raise ValueError("Official-source snapshots differ from the reviewed archive")
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA, help="directory for the generated JSONL files")
    args = parser.parse_args()
    sources = verify_archive(DATA)
    annotations = yaml.safe_load((DATA / "annotations.yml").read_text())
    documents, cases = build_calendar(annotations["calendar"], sources["snapshot_date"])
    rule_docs, rule_cases = build_rules(annotations["rules"], sources)
    documents.extend(rule_docs)
    cases.extend(rule_cases)
    write_jsonl(args.output / "documents.jsonl", map(asdict, documents))
    write_jsonl(args.output / "benchmark.jsonl", map(asdict, cases))
    print(f"Wrote {len(documents)} passages and {len(cases)} questions from the reviewed official-source archive")


if __name__ == "__main__":
    main()
