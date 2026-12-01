# Version-Aware Evidence Gating for Trustworthy University RAG

This project studies when a retrieval-augmented system should answer or abstain on university-policy questions. Its offline experiment includes **240 cases across 25 topics** checked against current and archived Texas A&M University Registrar calendars and selected Student Rules. The nine configurations compare BM25, dense LSA, hybrid retrieval, confidence-only abstention, and a full evidence gate with four ablations.

[Research paper (PDF)](deliverables/Final_Research_Paper.pdf) · [LaTeX source](paper/Study.tex) · [Class presentation](deliverables/Research_Presentation.pptx) · [Official study methods and sources](docs/OFFICIAL_STUDY.md) · [Archived metrics](results/tamu/metrics.json)

## Reproduce the official study

Use Python **3.13.12** with the reference environment in `requirements.txt`. From this directory:

```bash
python3.13 -m venv .study-venv
.study-venv/bin/python -m pip install -r requirements.txt
UNIRAG_PYTHON=.study-venv/bin/python sh scripts/reproduce_official.sh
```

This checks the source hashes, rebuilds the reviewed corpus, runs the tests, validates the benchmark, and evaluates all nine configurations with fixed settings and one numerical-library thread. No network or model download is needed after installing Python dependencies. The script writes the metrics, case predictions, evaluation rows, and risk–coverage thresholds to `results/tamu/`. In the existing recovered `.venv`, substitute `.venv/bin/python` for `.study-venv/bin/python`.

Run twice with separate output paths to verify the results without replacing the archived copy:

```bash
UNIRAG_PYTHON=.study-venv/bin/python \
  UNIRAG_STUDY_DATA=/tmp/unirag-recheck/data \
  UNIRAG_STUDY_RESULTS=/tmp/unirag-recheck/results \
  sh scripts/reproduce_official.sh
.study-venv/bin/python scripts/verify_study.py results/tamu /tmp/unirag-recheck/results
```

The comparison checks predictions, evaluation rows, metrics, risk–coverage points, inputs, and configurations. It excludes per-answer latency, machine and wall-time details, and differences in filesystem paths. The recorded software versions must match.

## Ask a question

```bash
PYTHONPATH=src .study-venv/bin/python -m unirag.cli demo \
  'When is the open registration deadline for Fall 2026?' \
  --term 'Fall 2026' --as-of 2026-11-30 --documents data/tamu/documents.jsonl
```

`--as-of` checks the date for which evidence must apply. This can differ from the academic event date. The JSON includes the extracted text, source URL and locator, and the gate decision. For a published university deadline, consult the linked source for updates.

## Build the paper and presentation

Install [Tectonic](https://tectonic-typesetting.github.io/en-US/) or a TeX distribution with `pdflatex`, then run:

```bash
UNIRAG_PYTHON=.study-venv/bin/python sh scripts/build_paper.sh
```

The script generates the tables and vector plots in `paper/generated/` from the archived evaluation and compiles the PDF. The first Tectonic build may fetch its TeX bundle. The reference PDF was compiled with Tectonic 0.16.9. To regenerate the separate PowerPoint after building the paper, install `python-pptx` and run `python scripts/build_slides.py` with that environment's Python.

## Tests, fixtures, and ingestion

```bash
PYTHONPATH=src .study-venv/bin/python -m unittest discover -s tests -v
```

To run the paper's worked example on its own, add `-p test_official_study.py -k registration_worked_example` after `-s tests`. It runs the same registration question with clean and conflicting evidence and verifies the exact outputs.

The synthetic benchmark is retained for regression testing. Run `UNIRAG_PYTHON=.study-venv/bin/python sh scripts/reproduce.sh` to rebuild it and produce results in `results/latest/`. See [fixture documentation](docs/DATA.md) and [scoring methodology](docs/METHODOLOGY.md).

The `ingest` command and [example manifest](config/sources.example.yml) are available for adding public HTML sources. This command is separate from the official archive builder. See `PYTHONPATH=src .study-venv/bin/python -m unirag.cli ingest --help` for options.
