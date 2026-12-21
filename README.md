<h1 align="center">🩺 EHR-RobustGym</h1>

<p align="center"><strong>Benchmarking and Training Agents for Robust Clinical Reasoning</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.39371"><img src="https://img.shields.io/badge/arXiv-2609.39371-B31B1B?style=flat-square" height="23" alt="Paper on arXiv"></a>
  <a href="https://www.modelscope.cn/datasets/qiaoyitong/EHR-RobustGym"><img src="https://img.shields.io/badge/ModelScope-Test%20Set-3370FF?style=flat-square" height="23" alt="Test set on ModelScope"></a>
  <a href="https://physionet.org/content/mimiciv/3.1/"><img src="https://img.shields.io/badge/PhysioNet-MIMIC--IV%203.1-087F79?style=flat-square" height="23" alt="MIMIC-IV 3.1 on PhysioNet"></a>
</p>

<p align="center">
  <a href="#evaluation-results">📊&nbsp;Results</a> &nbsp;
  <a href="#data-and-model-access">🔑&nbsp;Data</a> &nbsp;
  <a href="#installation">🛠️&nbsp;Setup</a> &nbsp;
  <a href="#citation">📚&nbsp;Cite</a>
</p>

**EHR-RobustGym** tests whether clinical agents can use electronic health records
to answer questions accurately and abstain when the evidence is insufficient.

## 📣 News

🚀 `2026-12-21` &nbsp; We've open-sourced the [interactive environment](ehr_gym/) and [evaluation code](evaluation/README.md).<br>
🎉 `2026-12-17` &nbsp; EHR-RobustGym has been accepted at **ICLR 2027**!<br>
📄 `2026-09-30` &nbsp; We posted our [paper on arXiv](https://arxiv.org/abs/2609.39371v1).

## Benchmark overview

Each Clean-Noise pair shares a clinical goal. The Clean question is answerable,
while the Noise question changes one necessary condition. For example, a
medication order may list a planned dose even when the administration record
says `Hold Dose`. An agent asked how much was administered must check that
record before answering. It queries the same database for both questions
using SQL and Python.

The full benchmark contains 5,486 pairs across six clinical intents and three
types of Noise (Record-level, Value-level, and Query-level). This release
provides the **1,008 test pairs (2,016 questions)**, their reference answers,
and the code to collect and score trajectories.

![Construction of Clean-Noise pairs and distribution of tasks across the benchmark](assets/construction_pipeline.png)

**How a test pair is built.** In the Record-level example, the Clean question
asks for the third potassium result and the Noise question asks for the
fourth. The same record contains only three results. [Paper, Figure 2](https://arxiv.org/pdf/2609.39371#page=4)

![Agent interaction with SQL and Python tools, outcome verification, and training from trajectories](assets/method_overview.png)

**How an answer is scored.** The agent sees each question in a separate
episode. On Clean questions, the verifier matches the answer to the reference.
On Noise questions, it checks that the agent returned `NULL` and that the tool
results the agent saw support abstention. [Paper, Figure 3](https://arxiv.org/pdf/2609.39371#page=5)

## Evaluation results

The paper evaluates seven unadapted models on the same 1,008 test pairs.
Across models, mean task success on a single attempt (Pass@1) is
**62.2% on Clean** and **37.9% on Noise**. Gemini and Kimi are one percentage
point apart on Clean and 21.3 points apart on Noise. [Paper, Table 2](https://arxiv.org/pdf/2609.39371#page=5)

![Paired bars showing each model's Clean and Noise task success, ordered by Clean score. Exact values are listed below.](assets/model_task_success.png)

<details>
<summary>View scores by model</summary>

| Model | Clean Pass@1 | Noise Pass@1 |
| --- | ---: | ---: |
| Gemini-3.1-Pro | 83.4% | 58.4% |
| Kimi-K2.5 | 82.4% | 37.1% |
| GPT-5.4 (xhigh) | 78.3% | 55.8% |
| DeepSeek-V3.2 | 74.6% | 53.5% |
| Claude Sonnet 4.6 | 62.5% | 26.3% |
| GPT-4.1 | 37.7% | 28.5% |
| Qwen3-235B-A22B | 16.7% | 5.6% |

</details>

## Data and model access

1. **Test set.** [Request access to EHR-RobustGym on ModelScope](https://www.modelscope.cn/datasets/qiaoyitong/EHR-RobustGym).
   After approval, use the same account to download the **2,016 test questions**,
   reference answers, pair metadata, and judge materials. Training data are not included.
2. **Database.** The package does not include the MIMIC-IV database. Apply for
   access to [MIMIC-IV 3.1 on PhysioNet](https://physionet.org/content/mimiciv/3.1/)
   and download the hospital and ICU files directly from PhysioNet.

Checkpoints and additional trajectories are available on request.
For questions, email Yitong Qiao ([qiaoyt@zju.edu.cn](mailto:qiaoyt@zju.edu.cn?cc=liulei1497@gmail.com)) and CC Lei Liu ([liulei1497@gmail.com](mailto:liulei1497@gmail.com)).

## Installation

Use Python 3.12 on Linux or macOS. From the root of this repository, create
separate environments for database conversion (DuckDB 1.4.5) and evaluation
(DuckDB 1.5.6).

```bash
python3.12 -m venv .venv-builder
.venv-builder/bin/python -m pip install -r database_builder/requirements.txt

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r evaluation/requirements.txt
```

## 1. Convert the MIMIC-IV CSVs to DuckDB

Keep the original `hosp/` and `icu/` directories and their **compressed
`.csv.gz` files**. The converter reads all 22 hospital tables and 9 ICU tables
directly from those files. For example, a local download can be arranged as:

```text
data/mimic-iv-3.1/
  hosp/   # admissions.csv.gz, patients.csv.gz, labevents.csv.gz, ...
  icu/    # icustays.csv.gz, chartevents.csv.gz, ...
```

Set `--source-csv-root` to the directory containing both folders. If your
download is already elsewhere, change that argument to use it in place.

```bash
.venv-builder/bin/python database_builder/build_transformed_duckdb.py \
  --source-csv-root ./data/mimic-iv-3.1 \
  --source-schema ./database_builder/schema_mapping/mimic_iv_3_1_source_schema.yaml \
  --mapping ./database_builder/schema_mapping/mimic_iv_3_1_star_mapping.yaml \
  --output-database ./data/mimic_iv_star.duckdb
```

The converter reads each CSV with its [declared column types](database_builder/schema_mapping/mimic_iv_3_1_source_schema.yaml)
and applies the benchmark's [table and column mapping](database_builder/schema_mapping/mimic_iv_3_1_star_mapping.yaml).
The mapping follows the EHR-ChatQA Star naming convention and preserves the source
fields and values. Both the agent and the reference SQL use the names on the right.

| MIMIC-IV table | DuckDB table | Example column mappings |
| --- | --- | --- |
| `hosp/admissions` | `hospitaladmissions` | `hadm_id` → `admissionid`, `admittime` → `admitdatetime` |
| `hosp/labevents` | `labresults` | `subject_id` → `patientid`, `valuenum` → `resultvalue`, `valueuom` → `resultunit` |
| `icu/icustays` | `icuepisodes` | `stay_id` → `icuadmissionid`, `intime` → `admitdatetime` |

The only added column is `hospitaladmissions.age`. The converter joins admissions
to patients on `subject_id` and computes age at admission as
`anchor_age + year(admittime) - anchor_year`.

Use a new output path and allow room for the CSVs, temporary files, and the
finished database (about 17 GB). After the builder prints `Database ready`,
check the database in the active evaluation environment:

```bash
python - <<'PY'
import duckdb

with duckdb.connect("data/mimic_iv_star.duckdb", read_only=True) as db:
    print(len(db.sql("SHOW TABLES").fetchall()), "tables")
    print(db.sql("SELECT patientid, admissionid, age FROM hospitaladmissions LIMIT 0").columns)
PY
```

You should see `31 tables` and `['patientid', 'admissionid', 'age']`. Use this
same DuckDB file for the examples and the full evaluation.

## 2. Install the approved test package

Download the [test package](https://www.modelscope.cn/datasets/qiaoyitong/EHR-RobustGym) with your approved ModelScope account. Place its
`test/`, `prompts/`, and `judge_data/` directories under `data/` as shown below.

```text
data/
  mimic_iv_star.duckdb
  test/
    questions.jsonl       # Model-visible questions
    references.jsonl      # Reference answers and scoring fields
    metadata.jsonl        # Pair IDs and Clean/Noise labels
  prompts/                # Clean and Noise judge instructions
  judge_data/             # Terminology and evidence definitions for the judge
```

The runner joins questions and references by `item_id`. Only the question is
passed to the agent. See [test data](data/README.md) for field definitions.

## 3. Connect your model and run the six examples

Set the endpoint, key, and model ID for an OpenAI-compatible Chat Completions
service authorized to process these data. It should return `usage.prompt_tokens`
so the runner can enforce the input budget. Run model-generated Python in an
isolated environment. The agent gets a read-only DuckDB connection named `conn`.

```bash
export OPENAI_BASE_URL="https://your-model-service.example/v1"
export OPENAI_API_KEY="YOUR_API_KEY"
export MODEL_NAME="YOUR_MODEL_NAME"
```

The judge uses `gpt-5.2` with high reasoning effort and structured JSON responses.
By default it uses the model service. To use a separate authorized judge service,
set `EHR_JUDGE_BASE_URL` and `EHR_JUDGE_API_KEY` in your shell. The
[six examples](examples/README.md) cover all three Noise types:

```bash
python -m evaluation.run \
  --database ./data/mimic_iv_star.duckdb \
  --questions ./examples/questions.jsonl --references ./examples/references.jsonl \
  --model "$MODEL_NAME" --temperature 0 --thinking off --workers 2 \
  --judge standard \
  --output ./outputs/examples_01
```

You can try the examples while waiting for the test package by omitting
`--judge`. Questions that require review stay pending until you install the
judge materials and run the scoring command in the [examples guide](examples/README.md).

## 4. Evaluate all 2,016 test questions

Use a fresh output directory. First collect one trajectory per question with
the standard 4K output budget. For models with built-in reasoning, omit
`--thinking off`. If the model does not accept a temperature, use
`--temperature default`. See [model settings](evaluation/README.md).

```bash
python -m evaluation.run \
  --database ./data/mimic_iv_star.duckdb \
  --questions ./data/test/questions.jsonl \
  --model "$MODEL_NAME" --temperature 0 --thinking off \
  --max-new-tokens 4096 --workers 16 \
  --output ./outputs/test_01
```

Each episode allows 20 model responses and 65,536 input tokens. Adjust
`--workers` to your service capacity. Add `--resume` to the same command to
complete an interrupted run or retry failed episodes.

## 5. Score the saved trajectories

Run the scorer on the same directory. It reads the reference answers and
judge materials from Step 2 without calling the agent again.

```bash
python -m evaluation.score --output ./outputs/test_01 \
  --references ./data/test/references.jsonl \
  --judge standard --workers 16
```

**Clean** first compares the complete answer against the reference. The judge
reviews only answers the rules cannot resolve. **Noise** requires a `NULL`
answer and an executed tool call. The judge checks whether the evidence
visible to the agent supports abstention and cites the relevant tool turns.

| Output in `outputs/test_01/` | What to read |
| --- | --- |
| `summary.json` | Clean and Noise success rates in `task_success_percent` (0–100). Check that each condition has 1,008 scored questions and zero pending. |
| `trajectory_*.json` | One file per question. `result.agent_trace` contains the interaction, `result.submission` holds the final answer, and `outcome.task_success` is the score. |

If a judge request fails, rerun the scoring command. Completed scores are
retained. A condition's rate stays `null` until all its questions are scored.
For training with your own data, see the [optional verl integration](training/README.md).

## Citation

```bibtex
@misc{qiao2026ehrrobustgym,
  title = {{EHR-RobustGym}: Benchmarking and Training Agents for Robust Clinical Reasoning},
  author = {Yitong Qiao and Yancheng Jin and Lei Liu and Yue Shen and Jian Wang and Jinjie Gu and Zhixuan Chu},
  year = {2026},
  eprint = {2609.39371},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2609.39371}
}
```

## License

Original code is licensed under [MIT](LICENSE). The test questions and reference
answers follow the [PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/mimiciv/view-license/3.1/)
and its [data use agreement](https://physionet.org/content/mimiciv/view-dua/3.1/).
