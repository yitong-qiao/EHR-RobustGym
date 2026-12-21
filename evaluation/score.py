"""Score saved trajectories without making agent requests."""
import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .scoring import score_trajectory, summarize


def write_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def score_and_save(record, path, judge):
    try:
        record['outcome'] = score_trajectory(record, judge)
    except Exception as exc:
        record['outcome'] = {'task_success': None, 'status': 'scoring_error',
                             'error_type': type(exc).__name__}
    write_json(path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='Existing trajectory directory')
    parser.add_argument('--references', type=Path,
                        help='Reference JSONL if trajectories were collected without scoring')
    parser.add_argument('--judge', help='standard for full scoring, or module:function for a custom Noise judge')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--rescore', action='store_true', help='Also replace completed scores')
    args = parser.parse_args()
    references = None
    if args.references:
        rows = [json.loads(line) for line in args.references.read_text().splitlines() if line.strip()]
        references = {r['item_id']: r for r in rows}
        if len(rows) != len(references):
            parser.error('Duplicate reference item_id')

    def score_one(job):
        path, record = job
        if args.rescore or record.get('outcome', {}).get('task_success') is None:
            score_and_save(record, path, args.judge)
        return record

    with (args.output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = sorted(args.output.glob('trajectory_*.json'))
        if not paths:
            parser.error('No saved trajectories found')
        records = [json.loads(path.read_text()) for path in paths]
        ids = [r['result']['item_id'] for r in records]
        if len(set(ids)) != len(ids) or (references is not None and set(ids) != set(references)):
            parser.error('Trajectory and reference item IDs must match one-to-one. Resume collection first.')
        for record in records:
            result = record['result']
            if result.get('run_error') or not result.get('completed'):
                parser.error('Incomplete trajectory. Resume collection first.')
            if references is not None:
                reference = references[result['item_id']]
                if record.get('reference', reference) != reference:
                    parser.error('Saved trajectory and supplied reference differ')
                record['reference'] = reference
            if 'reference' not in record:
                parser.error('Supply --references for unscored trajectories')
            question = record['reference']['user_question']
            if result['agent_trace'][1]['content'] != f'Question: {question}\n\n':
                parser.error('Reference and model-visible question differ')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(score_one, zip(paths, records)))
        summary = summarize(records)
        write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
