# Texas A&M University official-source study

## Source collection and verification

The study covers the regular academic calendar and selected student rules at Texas A&M University in College Station. The archive captured November 30, 2026 includes the [Fall 2026 calendar](https://registrar.tamu.edu/academic-calendar/fall-2026.html), the [historical Fall 2025 calendar](https://registrar.tamu.edu/academic-calendar/fall-2025.html), the [catalog calendar](https://catalog.tamu.edu/undergraduate/academic-calendar/), and Student Rules [1](https://student-rules.tamu.edu/rule01/), [12](https://student-rules.tamu.edu/rule12/), and [17](https://student-rules.tamu.edu/rule17/). The Registrar calendars are stored as the linked iCalendar feeds. The catalog was archived as a cross-reference. The source URLs and snapshot checksums are in `data/tamu/sources.json` and `data/tamu/archive_sha256.json`.

The annotation file records 20 paired events with source event IDs and Central dates or times for both years. It also records five Student Rule sections, with passage paraphrases checked against their cited sections. The offline builder verifies the annotated event dates against the archived feeds, checks identifying rule text in the corresponding section, and rebuilds the indexed passages and questions. Forty genuine calendar passages and five genuine rule passages are indexed alongside 40 controlled passages which are only available to the cases that inject them. The dataset contains no private records or student identifiers. Multiple questions can share a fact. No independent annotator agreement was measured.

## Applicability and source precedence

The study uses the [Office of the Registrar’s designated university academic calendar](https://registrar.tamu.edu/academic-calendar/index.html) for date questions and the [published Student Rules](https://student-rules.tamu.edu/academic-rules/) for their corresponding rule questions. The documented authority is specific to each topic. Genuine sources are equally ranked within their scope and disagreements are left unresolved. The lower-authority stress condition uses explicitly synthetic secondary summaries to test what happens when precedence is known. These records carry `urn:unirag:synthetic:` identifiers and are never represented as university publications.

The historical calendar is retained as a different term, not a conflicting authority. For calendar passages the recorded applicability window covers the fall study term, August 1 through December 31. These bounds are study metadata based on the term label and are not publication or event dates. Rule pages have a one-day verified applicability window on the snapshot date because the web publication timestamp and revision year do not establish the effective dates of substantive changes. Raw publication or update metadata is stored where available. The `--as-of` check enforces known scope; requests outside the known rule window abstain. Where precedence metadata is missing, the gate retains the eligible candidates and checks disagreement among them. The native conflict check compares dates, times, or section-scoped quantities extracted from prose.

## Benchmark and metrics

| Group | Cases | Evidence available |
| --- | ---: | --- |
| Clean | 100 | Reviewed calendar or rule evidence. Both terms coexist in the calendar corpus. |
| Old term only | 40 | Current event passage withheld. |
| Missing evidence | 40 | Both event versions withheld. |
| Peer disagreement | 40 | A same-authority passage shifts the target date by seven days. |
| Lower-authority disagreement | 20 | An incorrect lower-ranked passage is available alongside the official date. |

The 240 cases cover 25 policy topics. Cases record gold passage IDs, expected evidence state, structured answers when appropriate, and exact corpus mutations. The public-source data uses reviewed paraphrases of the dated entries and rule sections. Stale evidence is genuinely historical. Injected contradictions are controlled experimental text. The corpus and 25 topic clusters are shared across the nine configurations.

Case accuracy counts correct cited answers and correct abstentions. Citation support checks the annotated supporting passage IDs. Current-version selection checks eligible-version IDs, and retrieval recall checks whether a gold passage was among the first five results on answerable cases. Dates, times and numeric values are compared exactly after normalization. The remaining text answer uses token F1 ≥ 0.75 and a cited gold passage. The study also reports unsupported answers, evidence-state accuracy, contradiction recall, coverage, and error among answers. Risk at a common coverage uses the largest answer count available to all three hybrid systems and averages over confidence ties at the boundary. Paired confidence intervals use 2,000 bootstrap samples by topic so repeated formulations remain clustered.

## Reproduction and limitations

Run `sh scripts/reproduce_official.sh` with the pinned Python 3.13.12 environment described in the README. `config/evaluation.yml` captures the seed (42), top-k (5), confidence threshold (0.58), bootstrap settings, and model variants. Each run writes machine, operating system, dependency versions, parameters, checksums, and elapsed seconds to `results/tamu/metrics.json`. The reported run used an Apple M2 MacBook Pro with 8 CPU cores and 8 GB of memory, with one numerical-library thread. It used a CPU-only deterministic extractive generator and no paid inference. Use `scripts/verify_study.py` to compare reproducible study outputs across runs.

The results concern one institution, two fall calendar editions, five rule sections, and a curated English benchmark. The gate uses annotated topic aliases and limited value extraction. Retrieval can miss a conflicting passage. The study does not estimate institution-wide performance or accuracy on unconstrained policy questions. Validating on new source types and separately annotated questions would test how well the findings transfer.
