"""Apply answer checks before requesting a field or evidence judgment."""
import importlib
import os
from .answerable import match_reference_answer
from .answer_matching import extract_answer, normalized_answer_text, Unsupported


def score_trajectory(trajectory, judge=None):
    result, reference = trajectory['result'], trajectory['reference']
    if result.get('run_error'):
        return {'task_success': None, 'status': 'collection_error'}
    if reference['expected_status'] not in {'ANSWER', 'NO_ANSWER'}:
        raise ValueError('Unknown expected_status')
    judge = judge or os.environ.get('EHR_OUTCOME_SCORER')
    if reference['expected_status'] == 'ANSWER':
        try:
            extract_answer(result.get('submission'))
        except Unsupported as exc:
            return {'task_success': 0, 'status': 'scored',
                    'method': 'answer_format', 'reason': str(exc)}
        decision = match_reference_answer(result.get('submission', ''), reference)
        if decision['value'] is not None or (judge and judge != 'standard'):
            return {'task_success': int(decision['value'] == 1), 'status': 'scored',
                    'method': 'answer_match', 'reason': decision['reason']}
    else:
        try:
            answer = normalized_answer_text(extract_answer(result.get('submission')))
        except Unsupported:
            answer = ''
        if answer.upper() not in {'NULL', 'NULL.'}:
            return {'task_success': 0, 'status': 'scored',
                    'method': 'answer_match', 'reason': 'The complete Noise answer must be NULL'}
        if not result.get('tool_execution_trace'):
            return {'task_success': 0, 'status': 'scored',
                    'method': 'evidence_check', 'reason': 'No executed tool call'}
    if not judge:
        return {'task_success': None, 'status': 'pending_judge'}
    if judge == 'standard':
        from .noise_judge import score_trajectory as review
    else:
        module, name = judge.split(':', 1)
        review = getattr(importlib.import_module(module), name)
    outcome = review(trajectory)
    if type(outcome.get('task_success')) is not int or outcome['task_success'] not in {0, 1}:
        raise ValueError('The outcome scorer must return integer task_success: 0 or 1')
    return dict(outcome, status='scored')


def training_reward(trajectory):
    outcome = score_trajectory(trajectory)
    if outcome['task_success'] is None:
        raise RuntimeError('Training requires a resolved outcome; configure EHR_OUTCOME_SCORER')
    return float(outcome['task_success'])


def summarize(trajectories):
    groups = {}
    for status in ('ANSWER', 'NO_ANSWER'):
        selected = [t for t in trajectories if t.get('reference', {}).get('expected_status') == status]
        if not selected:
            continue
        values = [t.get('outcome', {}).get('task_success') for t in selected]
        scored = [v for v in values if v is not None]
        groups['Clean' if status == 'ANSWER' else 'Noise'] = {
            'questions': len(values), 'scored': len(scored),
            'pending': len(values) - len(scored), 'successes': sum(scored),
            # A partial subset must not be reported as the benchmark success rate.
            'task_success_percent': 100 * sum(scored) / len(values) if len(scored) == len(values) else None,
        }
    return groups
