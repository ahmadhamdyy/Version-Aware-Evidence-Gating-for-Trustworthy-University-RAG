#!/usr/bin/env python3
"""Regenerate the course presentation from the archived official study."""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches as SlideInches, Pt as SlidePt

from build_paper_assets import HYBRIDS, LABELS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'deliverables'
TITLE = 'Version-Aware Evidence Gating for Trustworthy University RAG'
TEAM = 'Ahmed Elallaf, Mohamed Elsayed, and Zeyad Abdelrazek'


def pct(value: float) -> str:
    return f'{value:.1%}'


def metrics_rows(systems):
    for key, name in LABELS.items():
        entry = systems[key]['overall']
        yield name, pct(entry['accuracy']), pct(entry['coverage']), pct(entry['selective_risk'])


def slide(prs, title, bullets):
    page = prs.slides.add_slide(prs.slide_layouts[1])
    page.shapes.title.text = title
    page.shapes.title.width = SlideInches(11.8)
    content = page.placeholders[1]
    content.width = SlideInches(11.8)
    frame = content.text_frame
    for index, bullet in enumerate(bullets):
        paragraph = frame.paragraphs[0] if not index else frame.add_paragraph()
        paragraph.text = bullet
        paragraph.font.size = SlidePt(23)
        paragraph.space_after = SlidePt(14)
    return page


def make_slides(metrics, figure):
    prs = Presentation()
    prs.slide_width, prs.slide_height = SlideInches(13.333), SlideInches(7.5)
    page = prs.slides.add_slide(prs.slide_layouts[0])
    page.shapes.title.text = TITLE
    page.shapes.title.width = SlideInches(11.8)
    page.placeholders[1].text = f'{TEAM}\nCourse research presentation'
    page.placeholders[1].width = SlideInches(11.8)
    slide(prs, 'Research question', (
        'Can a version-aware evidence gate reduce unsupported or outdated university-policy answers?',
        'Compare standard RAG, confidence-only abstention, and a gate at the same answer coverage.',
    ))
    slide(prs, 'Official-source benchmark', (
        '240 cases over 25 topics from Texas A&M University, College Station.',
        'Fall 2026 and Fall 2025 Registrar calendars, plus five Student Rule sections.',
        '100 clean cases and 140 stress cases covering stale, missing, peer conflict, and lower-authority conflict.',
        'Reviewable official links, source snapshots, annotation records, and controlled data changes.',
    ))
    slide(prs, 'A decision before answering', (
        'Retrieve five passages with BM25, dense LSA, or hybrid search.',
        'Check topic coverage and whether the evidence applies to the term and date.',
        'Apply documented source precedence and abstain on unresolved contradictions.',
        'Use the same extractive generator and source citations across all systems.',
    ))
    systems = metrics['systems']
    matched = metrics['matched_coverage']['overall']
    slide(prs, 'Official-source results', tuple(
        f'{label} reached {accuracy} case accuracy at {coverage} coverage, with {risk} error among answers.'
        for label, accuracy, coverage, risk in metrics_rows(systems) if label in {LABELS[key] for key in HYBRIDS}
    ) + (f'At {pct(matched["coverage"])} common coverage, the gate had '
         f'{pct(matched["risk"]["hybrid_gate"])} error versus {pct(matched["risk"]["hybrid_standard"])} for each hybrid baseline.',))
    page = prs.slides.add_slide(prs.slide_layouts[5])
    page.shapes.title.text = 'Risk versus answer coverage'
    page.shapes.add_picture(str(figure), SlideInches(2.05), SlideInches(1.35), width=SlideInches(9.2))
    slide(prs, 'Ablations and the missed conflict', (
        f'Without the currency check, case accuracy fell to {pct(systems["gate_no_version"]["overall"]["accuracy"])}.',
        'Without the authority check, lower-authority disagreements caused avoidable abstentions.',
        'The full gate missed one withdrawal conflict because the peer passage fell outside the top five.',
    ))
    slide(prs, 'Takeaways and reproducibility', (
        'The full gate lowered error at matched coverage on this curated benchmark.',
        'The study covers one institution and primarily date and deadline questions.',
        'Run sh scripts/reproduce_official.sh to rebuild the study and verify the results.',
    ))
    prs.save(OUTPUT / 'Research_Presentation.pptx')


def main():
    OUTPUT.mkdir(exist_ok=True)
    metrics = json.loads((ROOT / 'results/tamu/metrics.json').read_text(encoding='utf-8'))
    make_slides(metrics, ROOT / 'paper/generated/risk-coverage.png')


if __name__ == '__main__':
    main()
