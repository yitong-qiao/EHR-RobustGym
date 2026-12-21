# Optional training

This directory connects the EHR environment to PPO and GRPO through
[verl 0.6.0](https://pypi.org/project/verl/0.6.0/). Evaluation does not require it.

## Installation

Use a separate Linux CUDA environment and install FlashAttention for its
PyTorch/CUDA build:

```bash
python -m pip install -r training/requirements.txt
```

## Data

Provide your own training questions, reference answers, SFT checkpoint, and Noise
scorer. Training data are not released; keep the test set for evaluation only.
The configuration uses 1,000 questions, 250 updates, four questions per update,
eight trajectories per question, and temperature 0.6. PPO and GRPO use the same
initialization and question set.

From the `EHR-RobustGym/` directory, prepare inputs (`data/continuation/` holds your own data):

```bash
python -B -m training.prepare_data \
  --database ./data/mimic_iv_star.duckdb \
  --train-questions ./data/continuation/questions.jsonl \
  --train-references ./data/continuation/references.jsonl \
  --test-questions ./data/test/questions.jsonl \
  --test-references ./data/test/references.jsonl \
  --output ./data/verl
```

References stay outside policy messages. Tool observations are masked from the
policy loss.

## Run

Configure local paths and the [outcome scorer](../evaluation/README.md#scoring-scope):

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export EHR_STAR_DUCKDB="$PWD/data/mimic_iv_star.duckdb"
export EHR_BASE_MODEL="$PWD/models/sft_checkpoint"
export EHR_MODEL_LABEL=MODEL_NAME
export EHR_TRAIN_CODE="$PWD/training"
export EHR_TRAIN_DATA="$PWD/data/verl"
export EHR_TRAIN_OUTPUT="$PWD/outputs/grpo"
export EHR_OUTCOME_SCORER=evaluation.noise_judge:score_trajectory
export EHR_TRAIN_NODES=1
export EHR_GPUS_PER_NODE=8

python -m verl.trainer.main_ppo \
  --config-path "$EHR_TRAIN_CODE" --config-name grpo \
  'hydra.searchpath=[pkg://verl.trainer.config]'
```

Use `--config-name ppo` and another output directory for PPO. Adjust GPU count and
parallelism to fit the model. Unscored Noise trajectories stop training.
`EHR_TRAJECTORY_OUTPUT` optionally saves trajectories.
