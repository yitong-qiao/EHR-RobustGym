# Run six test questions

These three Clean-Noise pairs include questions and reference answers from the test set.

| Pair | Task | Scope | Noise type |
| --- | --- | --- | --- |
| `test_pair_000048` | First-listed diagnosis in a hospitalization | Patient | Record-level |
| `test_pair_000066` | Recorded dose of a heparin administration | Patient | Value-level |
| `test_pair_000671` | Most common antimicrobial dilution in a culture cohort | Population | Query-level |

## Run

Complete [installation](../README.md#installation) and
[database preparation](../database_builder/README.md) using authorized MIMIC-IV 3.1
files. Your model service must support Chat Completions and return token usage
(`usage.prompt_tokens`). From the `EHR-RobustGym/` directory:

```bash
export OPENAI_BASE_URL="YOUR_MODEL_SERVICE_BASE_URL"
export OPENAI_API_KEY="YOUR_API_KEY"

python -B -m evaluation.run \
  --database ./data/mimic_iv_star.duckdb \
  --questions ./examples/questions.jsonl \
  --references ./examples/references.jsonl \
  --model YOUR_MODEL_NAME --temperature 0 --thinking off \
  --output ./outputs/examples_01 \
  --workers 2
```

Use a fresh output directory. The runner saves six trajectories and `summary.json`.
Clean answers that require field review and Noise answers that require evidence
review remain `pending_judge`. To score them, obtain the judge materials through the
[data access process](../README.md#data-and-model-access), then run:

```bash
python -B -m evaluation.score \
  --output ./outputs/examples_01 \
  --judge standard
```

This reuses the saved trajectories; see
[scoring scope](../evaluation/README.md#scoring-scope).

## Files

- `questions.jsonl`: identifiers and model-visible questions.
- `references.jsonl`: answers and scoring fields.
- `metadata.jsonl`: pair identifiers and Clean/Noise conditions.

References and metadata are not passed to the agent. These examples remain
subject to MIMIC-IV data terms and are for evaluation only.
