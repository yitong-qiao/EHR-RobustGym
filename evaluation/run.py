"""Collect and optionally score question trajectories."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .client import ModelClient
from .harness import evaluate_one
from .score import score_and_save, write_json
from .scoring import summarize


def run_one(job):
    args, index, reference = job
    path = Path(args.output) / f'trajectory_{index:06d}.json'
    if args.resume and path.is_file():
        record = json.loads(path.read_text())
        if reference is not None and record.get('reference') != reference:
            raise ValueError(f'Reference changed for trajectory {index}. Use a new output directory.')
        if record['result'].get('completed') and not record['result'].get('run_error'):
            if reference is not None and record.get('outcome', {}).get('task_success') is None:
                score_and_save(record, path, args.judge)
            return {'reference': record.get('reference', {}), 'outcome': record.get('outcome', {})}
    os.environ['EHR_TOOL_FEEDBACK_FORMAT'] = 'text'
    os.environ['EHR_ANSWER_FORMAT'] = 'text'
    result = evaluate_one(args, index, model_client=ModelClient(args))
    record = {'result': result, 'run': {
        key: getattr(args, key) for key in ('model', 'temperature', 'max_steps',
                                          'max_input_tokens', 'max_new_tokens', 'thinking',
                                          'reasoning_effort', 'prompt_variant')
    }}
    if reference is not None:
        record['reference'] = reference
    write_json(path, record)
    if reference is not None:
        score_and_save(record, path, args.judge)
    return {'reference': reference or {}, 'outcome': record.get('outcome', {})}


def load_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r['item_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate item_id in input')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', dest='data_path', required=True)
    parser.add_argument('--database', dest='database_path', required=True)
    parser.add_argument('--references', help='Separate reference JSONL; never sent to the agent')
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, help='New output directory for this run')
    parser.add_argument('--resume', action='store_true', help='Continue the same run in its existing output directory')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--temperature', type=lambda x: None if x == 'default' else float(x),
                        default=0.0, help='Sampling temperature, or default to omit it')
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    parser.add_argument('--tokenizer-path')
    parser.add_argument('--prompt-variant', choices=['baseline', 'prompt_engineering'], default='baseline')
    parser.add_argument('--thinking', choices=['on', 'off', 'default'], default='default')
    parser.add_argument('--reasoning-effort', default='default')
    parser.add_argument('--api-retries', type=int, default=63,
                        help='Additional attempts after the first model request (default: 63)')
    parser.add_argument('--judge', help='standard for full scoring, or module:function for a custom Noise judge')
    args = parser.parse_args()
    if args.api_retries < 0:
        parser.error('--api-retries must be nonnegative')
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.thinking = {'on': True, 'off': False, 'default': None}[args.thinking]
    args.max_steps, args.max_input_tokens = 20, 65536
    args.schema_variant = 'star'
    questions = load_jsonl(args.data_path)
    if not questions:
        parser.error('The question file is empty')
    if any(set(q) != {'item_id', 'user_question'} for q in questions):
        parser.error('Questions must contain only item_id and user_question')
    references = {r['item_id']: r for r in load_jsonl(args.references)} if args.references else None
    if references is not None and set(references) != {q['item_id'] for q in questions}:
        parser.error('Question and reference item_id sets differ')
    for q in questions:
        if references is not None and references[q['item_id']]['user_question'] != q['user_question']:
            parser.error('Reference and model-visible question differ')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_file = output / 'run_config.json'
        config = {key: value for key, value in vars(args).items()
                  if key not in {'resume', 'workers', 'output', 'database_path', 'data_path', 'references', 'tokenizer_path'}}
        for key in ('data_path', 'references'):
            file = getattr(args, key)
            config[key] = hashlib.sha256(Path(file).read_bytes()).hexdigest() if file else None
        db = Path(args.database_path).resolve()
        settings = [str(db), db.stat().st_size, db.stat().st_mtime_ns, args.tokenizer_path,
                    os.environ.get('OPENAI_BASE_URL'), os.environ.get('EHR_JUDGE_BASE_URL'),
                    os.environ.get('EHR_JUDGE_MODEL'), os.environ.get('EHR_OUTCOME_SCORER')]
        config['environment_id'] = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
        if config_file.is_file():
            if json.loads(config_file.read_text()) != config:
                parser.error('Inputs or model settings changed. Use a new output directory.')
        elif any(p.name != '.run.lock' for p in output.iterdir()):
            parser.error('This directory has no saved run configuration. Use a new output directory.')
        else:
            write_json(config_file, config)
        run_batch(args, questions, references)


def run_batch(args, questions, references):
    jobs = [(args, i, references[q['item_id']] if references is not None else None)
            for i, q in enumerate(questions)]
    # Each environment runs in a process main thread for signal-based timeouts.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        trajectories = list(pool.map(run_one, jobs))
    if not all(t['reference'] for t in trajectories):
        print(f"Saved {len(trajectories)} trajectories. Run evaluation.score to compute scores.")
        return
    summary = summarize(trajectories)
    write_json(Path(args.output) / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
