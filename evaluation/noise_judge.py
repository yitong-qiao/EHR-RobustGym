"""Review unresolved Clean fields or visible evidence for Noise abstention."""
import os
import time
from functools import lru_cache
from pathlib import Path

from .answerable import build_answer_packet, validate_answer_verdict
from .evidence import build_packet, render_packet, validate_verdict


@lru_cache(maxsize=1)
def judge_client():
    from openai import OpenAI
    return OpenAI(
        api_key=os.environ.get('EHR_JUDGE_API_KEY') or os.environ.get('OPENAI_API_KEY'),
        base_url=os.environ.get('EHR_JUDGE_BASE_URL') or os.environ.get('OPENAI_BASE_URL'),
        timeout=180, max_retries=6,
    )


def outcome_format():
    def obj(properties):
        return {'type': 'object', 'properties': properties,
                'required': list(properties), 'additionalProperties': False}
    text = {'type': 'string'}
    check = obj({'scope_comparison': text, 'reason': text,
                 'evidence_ids': {'type': 'array', 'items': text},
                 'passed': {'type': 'boolean'}})
    return {'type': 'json_schema', 'json_schema': {
        'name': 'ehr_key_evidence', 'strict': True,
        'schema': obj({'evidence_check': check}),
    }}


def score_trajectory(trajectory, client=None):
    from openai import APIError
    noise = trajectory['reference']['expected_status'] == 'NO_ANSWER'
    if noise:
        packet = build_packet(trajectory)
        if not any(turn['executed'] for turn in packet['visible_tool_turns']):
            return {'task_success': 0, 'method': 'evidence_check',
                    'reason': 'No executed tool call'}
        prompt_path = Path(os.environ.get('EHR_JUDGE_PROMPT', './data/prompts/noise_judge_system.txt'))
    else:
        packet = build_answer_packet(trajectory)
        prompt_path = Path(os.environ.get('EHR_CLEAN_JUDGE_PROMPT', './data/prompts/clean_judge_system.txt'))
    messages = [{'role': 'system', 'content': prompt_path.read_text(encoding='utf-8')},
                {'role': 'user', 'content': render_packet(packet)}]
    client = client if client is not None else judge_client()
    model = os.environ.get('EHR_JUDGE_MODEL', 'gpt-5.2')
    for attempt in range(64):
        try:
            return request_verdict(client, model, messages.copy(), packet, noise)
        except (APIError, ValueError) as exc:
            if attempt == 63 or getattr(exc, 'status_code', None) in (400, 401, 403, 404, 413):
                raise RuntimeError('Judge request failed: ' + type(exc).__name__) from None
            time.sleep(61)


def request_verdict(client, model, messages, packet, noise):
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model, messages=messages, reasoning_effort='high',
            max_completion_tokens=8192,
            response_format=outcome_format() if noise else {'type': 'json_object'},
        )
        choice = response.choices[0]
        raw = choice.message.content or ''
        try:
            if choice.finish_reason != 'stop':
                raise ValueError('judge response did not complete')
            verdict = validate_verdict(raw, packet) if noise else validate_answer_verdict(raw)
        except ValueError as exc:
            if attempt:
                raise
            messages += [{'role': 'assistant', 'content': raw}, {
                'role': 'user',
                'content': 'The response failed validation: ' + str(exc) +
                           '. Re-evaluate the same materials. Return the exact JSON schema without line breaks '
                           'inside keys or strings. Ensure booleans agree with reasons. Use only existing '
                           'acquisition citations; never invent evidence or change the reference.',
            }]
            continue
        return dict(verdict, method='noise_evidence_judge' if noise else 'answer_field_judge',
                    judge_model=response.model)
