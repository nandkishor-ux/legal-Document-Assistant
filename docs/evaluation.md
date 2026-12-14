# Evaluation notes

## Current committed snapshot

The repository's `eval_summary_breakdown.json` is the source of truth for the aggregate numbers below. It records a run generated on 2026-09-01 with model `openai/gpt-oss-120b`.

| Item | Recorded value |
|---|---:|
| Questions | 15 |
| Answered | 11 |
| Refused | 4 |
| Correct refusals | 2 |
| Over-cautious refusals | 2 |
| Overall raw answer relevancy | 0.7796 |
| Refusal accuracy | 0.50 |

Answered question IDs: `F1`, `F2`, `F3`, `F4`, `F5`, `G1`, `G3`, `G4`, `G5`, `M2`, `M3`.

Refused question IDs: `G2`, `M1`, `O1`, `O2`. The recorded correct refusals are `O1` and `O2`; the over-cautious refusals are `G2` and `M1`.

The aggregate JSON stores `faithfulness`, `context_precision`, and `context_recall` as `null`. Do not substitute individual-question scores or an earlier answered-only subset for these missing aggregate values.

## Interpretation

- Answer relevancy of 0.7796 is the only non-null aggregate RAGAS score in this snapshot.
- Refusal accuracy is reported separately because refusing an out-of-corpus question is desirable, while refusing an answerable in-scope question is a failure.
- The 15-question set is hand-written and small. It is useful as a regression set, but it is not a broad legal-domain benchmark.
- The README documents M1 as a known cross-Act time-limit failure. M2 and M3 were answered in the recorded before/after pipeline comparison.

## Re-running and extending evaluation

The repository includes evaluation dependencies in `requirements.txt` (`ragas`, `datasets`, `langchain-openai`, and `langchain-community`). The exact runner and environment variables should be checked in the current evaluation scripts before execution; this note does not assume a command or API-key name that is not established by the checked-in artifacts.

Before publishing new headline metrics:

1. Record the Git commit, model/provider identifiers, dataset version, and run timestamp.
2. Preserve the per-question outputs and metric results, including failures and refusals.
3. Report the number of questions scored for each metric. Never average only successful calls without disclosing the denominator.
4. Separate answered-question quality from refusal behavior. Include correct refusals and over-cautious refusals as distinct counts.
5. Keep historical runs separate when the retrieval corpus, prompts, models, or evaluation questions change.
6. Add a larger, reviewed test set before making broad claims about legal-answer quality.
7. Manually audit citations against the official Act or judgment text; automated RAGAS scores do not establish legal correctness.

## Suggested next evaluation additions

These are recommendations, not results already measured by the project:

- Retrieval: Recall@K, Precision@K, MRR, and nDCG on manually labelled relevant clauses.
- Generation: faithfulness and answer relevancy with explicit scored-question denominators.
- Citations: clause-level citation correctness and source-span support, manually audited on a sample.
- Refusal: in-scope answer rate, correct out-of-scope refusal rate, and over-refusal rate.
- Operations: latency and token/cost tracking by stage, with provider failures recorded separately.

## Safety and intended use

This is an academic engineering project, not a legal service. Evaluation scores are not a substitute for review by a qualified legal professional. Users should verify answers against official source material.
