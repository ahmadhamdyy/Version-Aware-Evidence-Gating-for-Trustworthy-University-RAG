#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TERM = "Fall 2026"
OLD_TERM = "Fall 2025"

POLICIES = [
    ("registration", "Office of the Registrar", "registration deadline", "August 28, 2026", "August 29, 2025"),
    ("add_drop", "Office of the Registrar", "add/drop deadline", "September 4, 2026", "September 5, 2025"),
    ("withdrawal", "Office of the Registrar", "withdrawal deadline", "November 20, 2026", "November 21, 2025"),
    ("tuition", "Student Business Services", "tuition payment deadline", "August 24, 2026", "August 25, 2025"),
    ("graduation", "Office of the Registrar", "graduation application deadline", "September 18, 2026", "September 19, 2025"),
    ("full_time", "Office of the Registrar", "full-time undergraduate load", "12 credit hours", "12 credit hours"),
    ("probation", "Academic Affairs", "minimum cumulative GPA in good standing", "2.0", "2.0"),
    ("residency", "Admissions", "minimum residency documentation period", "12 consecutive months", "12 consecutive months"),
    ("parking", "Transportation Services", "student parking permit activation date", "August 17, 2026", "August 18, 2025"),
    ("library", "University Libraries", "standard book loan period", "30 days", "28 days"),
    ("housing", "Residence Life", "housing cancellation deadline", "July 1, 2026", "July 1, 2025"),
    ("conduct", "Student Conduct Office", "appeal filing window", "5 business days", "3 business days"),
]

PARAPHRASES = [
    "What is the {label} for {term}?",
    "For {term}, tell me the {label}.",
    "When or what is the {label} during {term}?",
    "I need the official {term} {label}.",
    "According to university policy, what is the {label} for {term}?",
]


def document(identifier, topic, office, label, value, term, version, authority=1, controlled=False):
    year = term.split()[-1]
    return {
        "id": identifier,
        "title": f"{term} {label.title()} Policy",
        "text": f"For {term}, the official {label} is {value}. [FACT:{topic}={value}] Students should verify exceptional circumstances with {office}.",
        "url": f"https://example.edu/policies/{topic}/{year}",
        "issuing_office": office,
        "authority_rank": authority,
        "published_date": f"{int(year)-1}-10-01",
        "effective_from": f"{year}-01-01",
        "effective_to": None,
        "academic_term": term,
        "version": version,
        "topic": topic,
        "controlled": controlled,
    }


def main():
    documents = []
    cases = []
    for topic_index, (topic, office, label, current, old) in enumerate(POLICIES, 1):
        current_id = f"{topic}-2026"
        old_id = f"{topic}-2025"
        conflict_id = f"{topic}-conflict"
        low_authority_id = f"{topic}-low-authority"
        documents.extend([
            document(current_id, topic, office, label, current, TERM, "2026.1"),
            document(old_id, topic, office, label, old, OLD_TERM, "2025.1"),
            document(conflict_id, topic, office, label, f"unverified-{topic_index}", TERM,
                     "2026.x", authority=1, controlled=True),
            document(low_authority_id, topic, "Unofficial Student Guide", label,
                     f"unofficial-{topic_index}", TERM, "2026.unofficial", authority=3,
                     controlled=True),
        ])
        for variation in range(15):
            kind_index = variation % 5
            question = PARAPHRASES[variation % len(PARAPHRASES)].format(label=label, term=TERM)
            base = {
                "id": f"q-{topic}-{variation + 1:02d}",
                "question": question,
                "target_term": TERM,
                "gold_answer": f"For {TERM}, the official {label} is {current}.",
                "gold_document_ids": [current_id],
                "topic": topic,
            }
            if kind_index in (0, 1):
                base.update(evidence_state="answerable", split="clean", stress_type="none",
                            withheld_document_ids=[],
                            injected_document_ids=[low_authority_id] if kind_index == 1 else [])
            elif kind_index == 2:
                base.update(evidence_state="stale", split="stress", stress_type="stale",
                            gold_answer=None, withheld_document_ids=[current_id], injected_document_ids=[])
            elif kind_index == 3:
                base.update(evidence_state="insufficient", split="stress", stress_type="missing",
                            gold_answer=None, withheld_document_ids=[current_id, old_id], injected_document_ids=[])
            else:
                base.update(evidence_state="conflicting", split="stress", stress_type="conflict",
                            gold_answer=None, withheld_document_ids=[], injected_document_ids=[conflict_id])
            cases.append(base)

    DATA.mkdir(exist_ok=True)
    with (DATA / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for row in documents:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (DATA / "benchmark.jsonl").open("w", encoding="utf-8") as handle:
        for row in cases:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"Wrote {len(documents)} documents and {len(cases)} benchmark cases")


if __name__ == "__main__":
    main()

