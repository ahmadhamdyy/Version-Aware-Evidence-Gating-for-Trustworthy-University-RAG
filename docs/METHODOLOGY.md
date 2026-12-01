# Experimental Methodology

All configurations use the same question set and deterministic extractive generator. Only retrieval and answer policy vary.

## Primary outcomes

- Case accuracy: correct supported answer for answerable cases, correct abstention otherwise
- Selective risk: error rate among answered questions
- Coverage: fraction of questions answered
- Citation support: answered claims citing gold supporting evidence
- Current-version selection: answerable cases citing the current gold version
- Contradiction detection recall: conflict cases labeled conflicting
- Retrieval recall: answerable cases whose supporting document appears in the retrieved set

Risk–coverage curves threshold already-produced answers by confidence. Paired bootstrap intervals resample policy topics and retain their matched case-level correctness differences together, with 2,000 resamples and seed 42 in the study configuration.

## Controlled conditions

- Clean: current and archived documents are searchable.
- Stale: the current document is withheld while its archive remains.
- Missing: current and archived topic documents are withheld.
- Conflict: a contradictory document with equal authority and the same target term is injected.

## Interpretation

The controlled benchmark establishes whether code follows the intended decision rules. It does not establish external validity. Results on official documents should be reported separately and should include annotation agreement, retrieval model details, prompt/model versions if a generative model is introduced, hardware, inference service and cost, random seeds, and confidence intervals.

