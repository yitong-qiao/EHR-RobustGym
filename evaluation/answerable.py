"""Match Clean answers and prepare unresolved fields for review."""
import ast
import json
from .answer_matching import (
    extract_answer, answer_match, answer_fields, table_equal,
    reference_precisions, Unsupported,
)


def match_reference_answer(submission, reference):
    """Match the complete Answer field, including direct ordered value lists."""
    decision = answer_match(submission, reference)
    if decision['value'] is not None:
        return decision
    try:
        text = extract_answer(submission)
        try:
            values = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            values = None
        if isinstance(values, (tuple, list)):
            for candidate in answer_fields(reference):
                rows = [list(r) for r in values] if values and all(isinstance(r, (tuple, list)) for r in values) else [list(values)]
                actual = {'columns': candidate['columns'], 'rows': rows}
                try:
                    if table_equal(actual, candidate, reference_precisions(reference.get('star_gold_sql', '')),
                                   unordered=reference.get('contract_family') == 'multi_icu_lab_medication_chain'):
                        return {'value': 1, 'reason': 'ordered direct values match the requested fields'}
                except Unsupported:
                    continue
    except Unsupported:
        pass
    return decision


def build_answer_packet(trajectory):
    reference = trajectory['reference']
    truth = {'question': reference['user_question'],
             'reference_answer': reference.get('reference_answer', ''),
             'accepted_reference_tables': answer_fields(reference),
             'continuous_relative_tolerance': 0.02}
    if 'modal_reported_dilution' in reference['expected_answer']['columns']:
        truth['reference_field_definitions'] = {
            'admission_count': 'Total distinct eligible admissions across all reported values, not the frequency of the mode.',
            'patient_count': 'Total distinct eligible patients across all reported values, not the frequency of the mode.',
            'modal_reported_dilution': 'A most frequently reported dilution; its frequency is not supplied by these count fields.',
        }
    return {'ground_truth': truth,
            'candidate_answer_field': extract_answer(trajectory['result'].get('submission'))}


def validate_answer_verdict(text):
    value = json.loads(text)
    if (not isinstance(value, dict) or set(value) != {'answer_check'} or
            not isinstance(value['answer_check'], dict) or set(value['answer_check']) != {'reason', 'passed'}):
        raise ValueError('answer verdict fields differ')
    check = value['answer_check']
    if type(check['passed']) is not bool or not isinstance(check['reason'], str) or not check['reason'].strip():
        raise ValueError('answer verdict invalid')
    value['task_success'] = int(check['passed'])
    return value
