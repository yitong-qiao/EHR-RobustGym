"""Convert explicitly selected question rosters and separate references to verl inputs."""
import argparse
import json
import os
from pathlib import Path

from evaluation.run import load_jsonl
from run_episode import Episode


def prepare(questions, references, split):
    questions = load_jsonl(questions)
    references = {r['item_id']: r for r in load_jsonl(references)}
    rows = []
    for question in questions:
        if set(question) != {'item_id', 'user_question'}:
            raise ValueError('Model input must contain only item_id and user_question')
        reference = references[question['item_id']]
        if reference['user_question'] != question['user_question'] or reference['split'] != split:
            raise ValueError('Question/reference text or split mismatch')
        rows.append(reference)
    return questions, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True)
    parser.add_argument('--train-questions', required=True)
    parser.add_argument('--train-references', required=True)
    parser.add_argument('--test-questions', required=True)
    parser.add_argument('--test-references', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq
    splits = {'train': prepare(args.train_questions, args.train_references, 'train'),
              'test': prepare(args.test_questions, args.test_references, 'test')}
    if {r['pair_id'] for r in splits['train'][1]} & {r['pair_id'] for r in splits['test'][1]}:
        raise ValueError('Training and test pair IDs overlap')
    if {q['item_id'] for q in splits['train'][0]} & {q['item_id'] for q in splits['test'][0]}:
        raise ValueError('Training and test question IDs overlap')
    os.environ['EHR_STAR_DUCKDB'] = args.database
    episode = Episode(args.train_questions)
    try:
        system = episode.system_prompt
    finally:
        episode.close()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for split, (questions, references) in splits.items():
        rows = []
        for question, reference in zip(questions, references):
            rows.append({
                'data_source': 'ehr_clean' if reference['expected_status'] == 'ANSWER' else 'ehr_noise',
                'agent_name': 'ehr_agent', 'ability': 'clinical_evidence',
                'prompt': [{'role': 'system', 'content': system},
                           {'role': 'user', 'content': 'Question: ' + question['user_question'] + '\n\n'}],
                'reward_model': {'style': 'rule', 'ground_truth': reference['expected_status']},
                'extra_info': {'index': len(rows), 'reference_json': json.dumps(reference, ensure_ascii=False)},
            })
        pq.write_table(pa.Table.from_pylist(rows), output / f'{split}.parquet')


if __name__ == '__main__':
    main()
