# Data Statement

## Included controlled dataset

The repository contains a synthetic, public-policy-style corpus created solely to reproduce the proposed experiment. It contains no student records, personal information, or assertions about current Texas A&M University policy.

Each document stores:

- stable identifier and title;
- source URL placeholder;
- issuing office and authority rank;
- publication and effective dates;
- academic term and version;
- policy topic;
- a flag identifying controlled injected evidence.

Each benchmark case stores its question, target term, expected answer when answerable, supporting document IDs, evidence-state label, clean/stress split, and exact withheld or injected document IDs.

## Composition

The 180 questions cover 12 topics. Each topic contributes 15 paraphrased questions: six clean answerable cases and nine stress cases, evenly divided among stale-only, missing-evidence, and conflict conditions.

## Intended use

The dataset supports software verification, controlled ablations, and evaluation-pipeline development. It is not suitable for advising students, evaluating general university knowledge, or estimating real deployment accuracy.

## Official-source study

For the final empirical study, authors should archive retrieved public documents, preserve retrieval dates and checksums, manually verify all question/answer pairs, document authority decisions, and obtain a second annotation for ambiguous cases. Redistribution rights and university terms should be reviewed before publishing archived content.

