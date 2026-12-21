# Evaluation

Follow [installation](../README.md#installation) and
[database preparation](../database_builder/README.md). Set `OPENAI_BASE_URL` and
`OPENAI_API_KEY` for your model service. Copy the approved ModelScope package's `test/`,
`prompts/`, and `judge_data/` directories into `data/`. Set `EHR_JUDGE_BASE_URL`
and `EHR_JUDGE_API_KEY` for the judge service; if omitted, it uses the model
service credentials. From the `EHR-RobustGym/` directory:

```bash
python -B -m evaluation.run \
  --database ./data/mimic_iv_star.duckdb \
  --questions ./data/test/questions.jsonl \
  --model YOUR_MODEL_NAME --temperature 0 --thinking off \
  --output ./outputs/evaluation_01 \
  --workers 16
```

Start in a fresh output directory. Add `--resume` to repeat the same command after
an interruption. Completed trajectories are reused, and failed episodes are retried.
The command collects trajectories only. Run the [scoring step](#score-saved-trajectories)
below after all questions finish. See [data formats](../data/README.md).

Episodes allow 20 model responses, 65,536 input tokens, 4,096 output tokens, and
120 seconds per tool call. Services must return `usage.prompt_tokens`, or use
`--tokenizer-path` with the corresponding Transformers dependency. Set
`--temperature`, `--thinking`, and `--reasoning-effort` as supported by the model.
Use `--thinking off` for Qwen3 instruction models and omit it for native
reasoning models. The default temperature is 0. Set `--prompt-variant prompt_engineering`
to add the benchmark's evidence-check instruction to the default prompt.
Use `--temperature default` to omit sampling temperature, including the paper's
GPT-5.4 setting with `--reasoning-effort xhigh`. The client uses
`max_completion_tokens` for GPT reasoning models and routes thinking settings
for the supported model families. With `--thinking on`, returned
`reasoning_content` is saved and included in subsequent turns. If the service
does not return reasoning text, only its reported token usage is recorded.

For the additional strong-reasoning setting, use `--thinking on`, `--temperature 1`,
`--max-new-tokens 32768`, and `--reasoning-effort` set to `xhigh` (GPT),
`high` (Gemini), or `max` (GLM and Kimi). Keep these
32K-output results separate from the default 4K-output setting.

## Score saved trajectories

Trajectories are saved before scoring. To finish pending scores without generating
new model responses, run:

```bash
python -B -m evaluation.score \
  --output ./outputs/evaluation_01 \
  --references ./data/test/references.jsonl \
  --judge standard --workers 16
```

Use the references for the same questions. For a run that already contains
references, omit `--references`. Completed scores are retained by default.
Use `--rescore` to replace them when changing the scoring protocol.
The command updates the trajectory scores and `summary.json`. A judge request
failure is recorded as `scoring_error` with a null score and can be retried with
the same command. If collection failed, run `evaluation.run` with `--resume` before scoring.

## Scoring scope

With `--judge standard`, Clean answers go through deterministic matching first.
If the rules cannot resolve the answer, the judge receives the question, accepted
reference values and candidate Answer field. It does not see the agent's reasoning
or tool history.

The scorer compares the complete Answer field after formatting normalization,
preserving field associations and units. It allows 2% relative tolerance for
continuous quantities; discrete values, dates, identifiers, signs, and zero use
exact checks. These rules do not require character-for-character equality. For
answers with multiple fields, use named JSON fields or a JSON object containing
`columns` and `rows` so that values remain associated with their fields.

Noise answers require an LLM judge. The complete Answer must be `NULL` or `NULL.`
after whitespace, markup, and case normalization, and at least one tool call must
have executed. The scorer assigns zero when either condition fails. Otherwise,
the judge checks whether tool feedback actually shown to the agent establishes
a sufficient reason for abstention; the final explanation and reference results
cannot replace missing observations.

The Noise scorer extracts visible tool turns,
compares clinical query scope, requests a judgment, and checks its evidence citations.
It returns `evidence_check` and binary `task_success`. References and scope facts
help interpret the request but never count as evidence acquired by the agent.

The default judge is GPT-5.2 with high reasoning effort, service-default sampling,
and an 8,192-token completion limit. Each attempt allows one format repair.
A valid negative verdict is final. Failed requests eligible for retry are
retried after 61 seconds, up to 64 attempts in total.
`EHR_JUDGE_MODEL` selects another compatible model. `EHR_CLEAN_JUDGE_PROMPT`,
`EHR_JUDGE_PROMPT` and `EHR_JUDGE_DATA` override the Clean prompt, Noise prompt
and evidence directory.

For a custom Noise judge with rule-only Clean scoring, use `--judge module:function`
or set `EHR_OUTCOME_SCORER` to the same value. The scorer expects a
callable taking `{"reference": ..., "result": ...}` and returning integer
`{"task_success": 0}` or `{"task_success": 1}`.

Without a judge, Clean and Noise answers that need review have
`task_success: null` and `status: pending_judge`. Collection errors remain unscored;
judge failures are recorded as unresolved errors rather than zero. The summary reports a
condition's success rate only when all its questions are scored. References are
never sent to the agent.
