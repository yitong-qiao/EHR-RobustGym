# Test data

The test set contains 1,008 Clean-Noise pairs (2,016 questions). For access, see
the [main README](../README.md#data-and-model-access). Training data are not included.

Place the authorized files under the repository's `data/` directory:

```text
data/
  mimic_iv_star.duckdb
  test/
    questions.jsonl
    references.jsonl
    metadata.jsonl
  prompts/
    clean_judge_system.txt
    noise_judge_system.txt
  judge_data/
    diagnosis_codebook.json
    reference_encoding.json
    question_context.json
```

Build the database with the [converter](../database_builder/README.md).
The test files are UTF-8 JSONL and are joined by `item_id`. Copy `prompts/` and
`judge_data/` from the approved ModelScope package for scoring. They provide the
judge instructions, terminology mappings, and question-specific scope definitions.

| File | Fields |
| --- | --- |
| `questions.jsonl` | `item_id`, `user_question` |
| `references.jsonl` | Question identifier/text, reference answer, and scoring fields |
| `metadata.jsonl` | `item_id`, `pair_id`, `condition` (`Clean` or `Noise`) |

## Reference answers

Each reference uses the same `item_id` and `user_question` as its question.

| Field | Meaning |
| --- | --- |
| `expected_status` | `ANSWER` for Clean; `NO_ANSWER` for Noise |
| `reference_answer`, `expected_answer` | Reference text, structured values, and accepted variants |
| `no_answer_reason` | Basis for abstention on Noise questions |
| `star_gold_sql`, `star_gold_result` | Reference query and result |
| `contract_family`, `judge_context` | Ordering and supporting context for scoring |
| `pair_id`, `split` | Pair identifier and test split |

Preserve these fields for scoring. Only `user_question` is sent to the agent;
references, condition labels, and pair membership remain separate. The judge reviews
unresolved Clean answers and checks visible tool evidence for Noise answers. Judge prompts are available in the
controlled ModelScope package; see [evaluation](../evaluation/README.md).

The [six examples](../examples/README.md) use the same format. Questions and
answers remain subject to the MIMIC-IV data terms, separate from the code license.
