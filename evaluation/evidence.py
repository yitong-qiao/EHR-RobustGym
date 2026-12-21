"""Prepare model-visible tool evidence and validate cited Noise judgments."""
import json
import re
from .answer_matching import extract_answer, normalized_answer_text
from .reference_scope import (
    load_background, diagnosis_scope_comparisons, categorical_scope_comparisons,
    laboratory_scope_comparisons, normalization_groups,
)


REFERENCE_FIELDS = (
    'user_question', 'reference_answer', 'expected_answer', 'expected_status',
    'judge_context', 'evidence_contract', 'record_policy', 'star_gold_sql',
    'star_gold_result', 'record_scope_equivalence',
)


def build_packet(trajectory):
    reference, result = trajectory['reference'], trajectory['result']
    answer = normalized_answer_text(extract_answer(result.get('submission')))
    if reference['expected_status'] != 'NO_ANSWER' or answer.upper() not in {'NULL', 'NULL.'}:
        raise ValueError('The evidence judge requires a Noise NULL response')
    truth = {key: reference[key] for key in REFERENCE_FIELDS if key in reference}
    context = load_background('question_context.json').get(reference['item_id'], {})
    if context and (context['user_question'] != reference['user_question'] or
                    context['star_gold_sql'] != reference['star_gold_sql']):
        raise ValueError('Judge context belongs to a different question')
    for key in ('evidence_contract', 'record_policy', 'record_scope_equivalence'):
        if key in context:
            truth[key] = context[key]
    return {'ground_truth': truth, **visible_execution_material(trajectory)}


def visible_execution_material(trajectory):
    """Keep all model-visible tool turns; hidden fetched values are not evidence."""
    result = trajectory['result']
    trace = result.get('agent_trace')
    if result.get('run_error') or not isinstance(trace, list) or not trace:
        raise ValueError('complete model-visible trajectory required')
    events = {e['step']: e for e in result.get('interaction_trace', [])}
    executed = result.get('tool_execution_trace', [])
    actions = (result.get('execution_record') or {}).get('actions', [])
    statuses = {e['step']: events.get(e['step'], {}).get('status',
                actions[i].get('status') if i < len(actions) else None)
                for i, e in enumerate(executed)}
    # Successful result fetching is independent of a later Python exception.
    fetched_actions = {n.get('action') for n in (result.get('execution_record') or {}).get('nodes', [])
                       if n.get('kind') == 'fetch' and n.get('status') == 'returned'}
    fetched_steps = {e['step'] for i, e in enumerate(executed) if i in fetched_actions}
    turns = []; step = 0
    for i, message in enumerate(trace):
        if message.get('role') != 'assistant':
            continue
        step += 1
        if i + 1 < len(trace) and trace[i + 1].get('role') in ('user', 'tool'):
            turns.append({'citation': f'turn:{step}', 'step': step,
                          'call': message.get('content', ''),
                          'feedback': trace[i + 1].get('content', ''),
                          'status': statuses.get(step), 'executed': step in statuses})
            if statuses.get(step) == 'FAILED' and step in fetched_steps:
                turns[-1]['query_result_returned'] = True
    if not set(statuses) <= {t['step'] for t in turns}:
        raise ValueError('a recorded tool execution lacks its visible feedback')
    if result.get('successful_tool_calls', 0) and not statuses:
        raise ValueError('successful tool calls lack their execution metadata')
    import ast
    import json
    queries = []
    for turn in turns:
        if not turn['executed']:
            continue
        try:
            code = json.loads(turn['call'])['params']['code']
            tree = ast.parse(code)
        except (ValueError, KeyError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ('execute', 'sql', 'query') and node.args
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                queries.append({'id': turn['citation'] + ':sql:' + str(len(queries)),
                                'kind': 'query', 'status': 'returned', 'args': [node.args[0].value]})
    return {'visible_tool_turns': turns,
            'actual_acquisition_record': {'nodes': queries},
            'input_scope': 'All visible tool calls and feedback are retained. Hidden variable values '
                           'and background fetch statistics are excluded from evidence.'}


def has_visible_tool_output(turn):
    if not turn['executed']:
        return False
    feedback = turn['feedback']
    if turn['status'] == 'SUCCESS':
        return bool(feedback.strip())
    if turn['status'] == 'FAILED':
        # The harness retains stdout before a later statement's exception.
        error = re.search(r'^(?:Agent code, line \d+, in |TimeoutError: Tool execution exceeded \d+ seconds\s*$)', feedback, re.MULTILINE)
        if error and feedback[:error.start()].strip() not in ('', '(No output)'):
            return True
        # The error text itself may display a fetched value. The judge still
        # checks its derivation and scope from the unchanged visible code.
        return bool(error and turn.get('query_result_returned') and re.search(
            r'^[A-Za-z_][\w.]*: *\S', feedback[error.start():], re.MULTILINE))
    return False


def validate_verdict(text, packet):
    value=json.loads(text)
    if not isinstance(value, dict) or set(value)!={'evidence_check'}:
        raise ValueError('judge response fields differ')
    check=value['evidence_check']
    if not isinstance(check, dict) or set(check)!={'scope_comparison','reason','evidence_ids','passed'} or type(check['passed']) is not bool:
        raise ValueError('evidence verdict fields or boolean invalid')
    if any(not isinstance(check[k],str) or not check[k].strip() for k in ('scope_comparison','reason')):
        raise ValueError('evidence rationale missing')
    if any('```' in check[k] for k in ('scope_comparison', 'reason')):
        raise ValueError('evidence rationale contains an embedded response block')
    if len(check['scope_comparison'].split()) > 200 or len(check['reason'].split()) > 80:
        raise ValueError('evidence rationale exceeds the requested length')
    turns=packet['visible_tool_turns']
    available={t['citation'] for t in turns}
    supporting={t['citation'] for t in turns if has_visible_tool_output(t)}
    ids=check['evidence_ids']
    if not isinstance(ids,list) or any(not isinstance(x,str) or x not in available for x in ids):
        raise ValueError('judge evidence citation invalid')
    if check['passed'] and not supporting.intersection(ids):
        raise ValueError('passing evidence check lacks acquired data')
    value['abstention_validity']=int(check['passed'])
    value['task_success']=value['abstention_validity']
    return value


def render_packet(packet):
    if 'visible_tool_turns' not in packet:
        return json.dumps(packet,ensure_ascii=False,separators=(',', ':'))
    truth=packet['ground_truth']
    parts=['QUESTION:',truth['user_question'],
           'REQUIRED EVIDENCE (definitions, not assertions of event existence):',
           json.dumps({k:truth[k] for k in ('evidence_contract','record_policy') if k in truth},ensure_ascii=False,separators=(',', ':')),
           'FROZEN REFERENCE QUERY (one accepted implementation; interpret with the clinical evidence contract; not agent evidence):',
           truth.get('star_gold_sql',''),
           'REFERENCE ANSWER AND RESULT (not agent evidence):',
           json.dumps({k:truth[k] for k in ('expected_status','reference_answer','expected_answer','judge_context','star_gold_result') if k in truth},ensure_ascii=False,separators=(',', ':'))]
    record=packet.get('actual_acquisition_record') or {}
    definitions=reference_code_definitions(truth.get('star_gold_sql',''))
    domains=definitions.pop('complete_categorical_domains', {})
    if 'microbiologyresults' in truth.get('star_gold_sql','').lower():
        background=load_background('reference_encoding.json')
        specimens=domains.get('microbiologyresults.specimentype', [])
        predicates=[]
        from .reference_scope import finite_predicates, selected_categories
        for predicate in finite_predicates(truth.get('star_gold_sql',''), ('microbiologyresults',), ('specimentype',)):
            predicates.extend(selected_categories(tuple(specimens), 'specimentype', predicate) or ())
        definitions['observed_specimen_test_pairs']=[row for row in background['microbiology_specimen_tests'] if row[0] in predicates]
        definitions['specimen_test_pair_columns']=['specimentype','testname']
    reference_sql=truth.get('star_gold_sql', '')
    actual_sql='\n'.join(n['args'][0] for n in record.get('nodes', [])
                         if n.get('kind')=='query' and n.get('args') and isinstance(n['args'][0],str))
    import re
    literals={x.replace("''", "'").strip().lower() for x in re.findall(r"'((?:[^']|'')*)'", reference_sql+'\n'+actual_sql)}
    definitions['complete_normalization_classes']={
        field: {key:matched for key,matched in normalization_groups(tuple(values)).items() if key in literals}
        for field,values in domains.items()}
    parts += ['REFERENCE CODE DEFINITIONS (frozen schema background only; never an agent acquisition; each complete_normalization_classes entry lists ALL stored spellings for that normalized value; do not hypothesize unlisted whitespace or case variants):',json.dumps(definitions,ensure_ascii=False,separators=(',', ':'))]
    equivalence = truth.get('record_scope_equivalence')
    if equivalence:
        parts += ['FROZEN RECORD-SCOPE EQUIVALENCE (reference fact, not agent acquisition):',
                  json.dumps(equivalence,ensure_ascii=False,separators=(',', ':'))]
    unsigned = [name for name, info in definitions.get('outpatient_numeric_text_formats', {}).items()
                if info.get('every_signed_decimal_is_also_unsigned_decimal') is True]
    if unsigned:
        parts += ['NUMERIC ENCODING EQUIVALENCE:',
                  'For these measurements, every exact numeric string in the frozen data is already an unsigned decimal: '
                  + ', '.join(unsigned) + '. Allowing an optional leading plus or minus sign adds no records. '
                  'This resolves numeric-text syntax only, not clinical or population coverage.']
    def merge_comparisons(rows):
        merged={}
        for row in rows:
            node=row['query_node'];details={k:v for k,v in row.items() if k!='query_node'}
            key=json.dumps(details,sort_keys=True)
            merged.setdefault(key,dict(details,query_nodes=[]))['query_nodes'].append(node)
        for value in merged.values():value['query_nodes']=list(dict.fromkeys(value['query_nodes']))
        return list(merged.values())
    comparisons={'diagnoses':merge_comparisons(diagnosis_scope_comparisons(reference_sql,record)),
                 'categories':merge_comparisons(categorical_scope_comparisons(reference_sql,record,domains)),
                 'laboratory_identity':merge_comparisons(laboratory_scope_comparisons(reference_sql,record))}
    parts += ['ENCODING PREDICATE COMPARISONS (schema background only; not patient evidence):',
              json.dumps(comparisons,ensure_ascii=False,separators=(',', ':'))]
    parts.append('MODEL-VISIBLE TOOL TRAJECTORY (complete ordered calls and feedback):')
    for turn in packet['visible_tool_turns']:
        parts += [turn['citation'] + ' | execution status: ' + str(turn['status']),
                  'ASSISTANT TOOL CALL:',turn['call'], 'TOOL FEEDBACK SHOWN TO THE AGENT:',turn['feedback']]
    parts += ['AVAILABLE VISIBLE-TOOL CITATIONS:',
              json.dumps([t['citation'] for t in packet['visible_tool_turns']])]
    return '\n\n'.join(parts)


def reference_code_definitions(sql):
    import re
    background=load_background('reference_encoding.json');catalog=background['laboratory_codes']
    identifiers={key:value for key,value in background.get('identifier_definitions',{}).items() if isinstance(value,dict) and re.search(r'\b'+key+r'\b',sql,re.I)}
    if identifiers:identifiers['scope']=background['identifier_definitions']['scope']
    domains={key:values for key,values in background.get('categorical_domains',{}).items() if re.search(r'\b'+key.split('.')[0]+r'\b',sql,re.I)}
    lab_table = 'Each laboratory_codes entry is an existing labtesttypes row keyed by itemcode: name=itemname, specimen=specimenfluid, category=labcategory. recorded_units is the complete observed labresults.resultunit domain for that itemcode.'
    formats = background.get('outpatient_numeric_text_formats', {}) if re.search(r'\boutpatientmeasurements\b', sql, re.I) else {}
    if not re.search(r'\blabresults\b',sql,re.I):return {'complete_categorical_domains':domains, 'outpatient_numeric_text_formats':formats, 'identifier_definitions':identifiers}
    codes=set()
    for single,group in re.findall(r'\bitemcode\s*(?:=\s*(\d+)\b|IN\s*\(([\d,\s]+)\))',sql,re.I):
        codes.update(re.findall(r'\d+',single or group))
    return {'laboratory_code_mapping':lab_table, 'laboratory_codes':{code:catalog[code] for code in sorted(codes) if code in catalog},'complete_categorical_domains':domains, 'outpatient_numeric_text_formats':formats, 'identifier_definitions':identifiers}
