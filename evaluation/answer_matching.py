"""Answer-field parsing, field binding, units and fixed numeric comparison."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
from fractions import Fraction
import html
import json
import re
import unicodedata


class Unsupported(Exception):
    pass


def require(value, reason):
    if not value:
        raise Unsupported(reason)


def verdict(value, reason, **details):
    return {'value': value, 'reason': reason, **details}


def clean(text):
    return ' '.join(unicodedata.normalize('NFC', str(text)).split())


from ehr_gym.env.structured_feedback import AUXILIARY_ANSWER_COLUMNS as AUXILIARY
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
# A declared acceptance threshold for continuous answers, not text similarity.
RELATIVE_TOLERANCE = Fraction(1, 50)
CONTINUOUS = {'value', 'dose_value', 'lab_value', 'median_metric', 'median_value',
              'median_early_value', 'median_window_value',
              'median_hours_to_first_event', 'median_hospital_day'}
# Only dimensional conversions that do not depend on an analyte or patient.
UNITS = {
    'mg': ('mass', '1'), 'g': ('mass', '1000'), 'mcg': ('mass', '.001'),
    'µg': ('mass', '.001'), 'ug': ('mass', '.001'),
    'mL': ('volume', '1'), 'ml': ('volume', '1'), 'L': ('volume', '1000'),
    'minute': ('time', '60'), 'minutes': ('time', '60'), 'min': ('time', '60'),
    'hour': ('time', '3600'), 'hours': ('time', '3600'), 'hr': ('time', '3600'),
    'day': ('time', '86400'), 'days': ('time', '86400'),
    'second': ('time', '1'), 'seconds': ('time', '1'),
    'sec': ('time', '1'), 's': ('time', '1'), 'h': ('time', '3600'),
    'gm': ('mass', '1000'), 'kg': ('mass', '1000000'), 'ng': ('mass', '.000001'),
    'dL': ('volume', '100'), 'uL': ('volume', '.001'), 'µL': ('volume', '.001'),
    'mol': ('amount', '1'), 'mmol': ('amount', '.001'), 'µmol': ('amount', '.000001'),
    'umol': ('amount', '.000001'),
    'lb': ('mass', '453592.37'), 'pound': ('mass', '453592.37'),
    'pounds': ('mass', '453592.37'),
}


def unit_signature(unit):
    unit = clean(unit).replace('μ', 'µ').replace('²', '2')
    # Only documented spelling aliases; case still distinguishes other units.
    unit = {'units': 'Units', 'UNIT': 'Units', 'unit': 'Units', 'g/dl': 'g/dL',
            'gram': 'g', 'grams': 'g', 'milligram': 'mg', 'milligrams': 'mg',
            'microgram': 'mcg', 'micrograms': 'mcg', 'lbs': 'lb',
            'dose': 'dose', 'doses': 'dose',
            'hospital day': 'hospital days'}.get(unit, unit)
    if unit in UNITS:
        dimension, factor = UNITS[unit]
        return dimension, Fraction(factor)
    parts = unit.split('/')
    if len(parts) == 2 and all(p in UNITS for p in parts):
        a, b = (UNITS[p] for p in parts)
        return a[0] + '/' + b[0], Fraction(a[1]) / Fraction(b[1])
    return 'literal:' + unit, Fraction(1)


def normalized_answer_text(answer):
    text = clean(html.unescape(answer).replace('**', '').replace('`', '')).replace('−', '-')
    text = text.replace('≤', '<=').replace('≥', '>=')
    # Commas disappear only inside correctly grouped numbers.
    return re.sub(r'(?<![\w.,])([+-]?\d{1,3}(?:,\d{3})+)(?=\b|\.)',
                  lambda m: m[1].replace(',', ''), text)


def extract_answer(submission):
    text = str(submission or '').strip()
    tags = re.findall(r'<Final_answer>(.*?)</Final_answer>', text, re.S | re.I)
    if tags:
        require(len(tags) == 1 and len(re.findall(r'</?Final_answer>', text, re.I)) == 2,
                'multiple or malformed final-answer blocks')
        outside = re.sub(r'<Final_answer>.*?</Final_answer>', '', text, flags=re.S | re.I)
        require(not re.search(r'(?mi)^\s*Answer:', outside), 'competing Answer outside final block')
        text = tags[0].strip()
    if not re.search(r'(?m)^\s*(?:Answer|Reasoning):',text):
        return text
    if re.fullmatch(r'Answer:\s*[^\n]+',text):
        return text.split(':',1)[1].strip()
    sections = re.search(r'(?m)^Answer:\s*(.*?)\n\s*Reasoning:\s*(.*)\Z', text, re.S)
    require(sections is not None and len(re.findall(r'(?m)^\s*(?:Answer|Reasoning):', text)) == 2,
            'unrecognized or ambiguous final sections')
    require(bool(sections[1].strip()), 'empty Answer field')
    return sections[1].strip()


def quantity_renderings(text):
    """Parse complete quantities; never scan prose for a nearby correct number."""
    quantity = r'(' + NUMBER + r')\s*([A-Za-zµμ%°][^(),;]*?)'
    text = re.sub(r'^(?:approximately|approx\.?|about)\s+', '', text, flags=re.I)
    dual = re.fullmatch(r'([^()]+)\s*\((?:approximately|approx\.?|about|or)\s+([^()]+)\)\.?', text, re.I)
    if dual:
        return quantity_renderings(dual[1].strip()) + quantity_renderings(dual[2].strip())
    # Mixed durations are one value. Repeated or increasing units are ambiguous.
    component = r'(' + NUMBER + r')\s*(days?|hours?|minutes?|seconds?)'
    parts = list(re.finditer(component, text))
    if len(parts) > 1:
        remainder = re.sub(component, '', text)
        require(re.fullmatch(r'[\s,]*(?:and[\s,]*)?', remainder) is not None,
                'extra content in a mixed duration')
        factors = [UNITS[m[2]][1] for m in parts]
        require(all(Fraction(a) > Fraction(b) for a, b in zip(factors, factors[1:])), 'ambiguous mixed duration units')
        require(all(number(m[1]) >= 0 for m in parts), 'signed mixed duration')
        seconds = sum(number(m[1]) * Decimal(UNITS[m[2]][1]) for m in parts)
        return [(str(seconds), 'seconds')]
    m = re.fullmatch(quantity, text)
    require(m is not None, 'not a complete quantity rendering')
    return [(m[1], m[2].rstrip('.'))]


def number(x):
    require(not isinstance(x, bool) and re.fullmatch(NUMBER, str(x)), 'not a finite numeric value')
    n = Decimal(str(x))
    require(n.is_finite(), 'nonfinite number')
    return n


def answer_fields(reference):
    expected = reference['expected_answer']
    alternatives = [expected, *expected.get('accepted_variants', [])]
    result = []
    for item in alternatives:
        cols = [c for c in item['columns'] if c not in AUXILIARY]
        if not cols:
            continue
        positions = [item['columns'].index(c) for c in cols]
        result.append({'columns': cols, 'rows': [[r[i] for i in positions] for r in item['rows']]})
        units = [c for c in cols if 'unit' in c]
        if len(cols) == 2 and len(units) == 1 and len(item['rows']) == 1:
            unit = item['rows'][0][item['columns'].index(units[0])]
            if unit is not None and re.search(r'(?:\(|\b(?i:in)\s+)' + re.escape(str(unit)) + r'(?=\)|[,.?]|\s|$)', reference.get('user_question','')):
                value_col = next(c for c in cols if c != units[0])
                result.append({'columns':[value_col], 'rows':[[item['rows'][0][item['columns'].index(value_col)]]]})
        if cols in (['median_hours_to_first_event'], ['median_hospital_day']):
            unit = 'hours' if cols == ['median_hours_to_first_event'] else 'days'
            result.append({'columns': cols + ['unit'], 'rows': [[r[positions[0]], unit] for r in item['rows']]})
        optional = [c for c in item['columns'] if c in AUXILIARY]
        for mask in range(1, 1 << len(optional)):
            selected = cols + [c for i, c in enumerate(optional) if mask & (1 << i)]
            positions = [item['columns'].index(c) for c in selected]
            result.append({'columns': selected, 'rows': [[r[i] for i in positions] for r in item['rows']]})
    return result


def atom_equal(actual, expected, column):
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if 'unit' in column:
        return clean(actual) == clean(expected)
    if column in {'diagnosis_code', 'procedure_code', 'code_version'}:
        # Punctuation is handled separately only for a known ICD version.
        return clean(actual).casefold() == clean(expected).casefold()
    if column in {'record_date', 'record_time'}:
        from datetime import datetime
        try:
            a, e = datetime.fromisoformat(str(actual)), datetime.fromisoformat(str(expected))
            return a == e
        except ValueError:
            return clean(actual) == clean(expected)
    try:
        return number(actual) == number(expected)
    except Unsupported:
        return clean(actual).casefold() == clean(expected).casefold()


@lru_cache(maxsize=16384)
def reference_precisions(sql):
    if not sql:
        return {}
    import duckdb
    parser = duckdb.connect(':memory:', config={'threads':1})
    try:
        data = json.loads(parser.execute('SELECT json_serialize_sql(?)', [sql]).fetchone()[0])
        require(not data.get('error') and len(data['statements']) == 1, 'reference SQL is not a single statement')
        node = data['statements'][0]['node']
        require(node['type'] == 'SELECT_NODE', 'reference projection is not a SELECT')
        result = {}
        for expr in node['select_list']:
            if expr.get('class') == 'FUNCTION' and expr.get('function_name') == 'round' and len(expr['children']) == 2:
                argument = expr['children'][1]
                if argument.get('class') != 'CONSTANT' or argument['value'].get('is_null'):
                    continue
                precision = argument['value']['value']
                if type(precision) is int and 0 <= precision <= 12 and expr.get('alias'):
                    result[expr['alias']] = precision
        return result
    finally:
        parser.close()


def quantity_equal(value, unit, target, target_unit, precision=None, continuous=True):
    a, e = number(value), number(target)
    unit, target_unit = clean(unit), clean(target_unit)
    actual_dimension, actual_factor = unit_signature(unit)
    target_dimension, target_factor = unit_signature(target_unit)
    require(actual_dimension == target_dimension, 'unit equivalence is not specified')
    ratio = actual_factor / target_factor
    converted = Fraction(a) * ratio
    if converted == Fraction(e):
        return True
    if not continuous or not e or not converted or (converted > 0) != (e > 0):
        return False
    if precision is not None:
        decimal_value = Decimal(converted.numerator) / Decimal(converted.denominator)
        if decimal_value.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP) == e:
            return True
    return abs(converted - Fraction(e)) <= RELATIVE_TOLERANCE * abs(Fraction(e))


def renderings_equal(renderings, target, target_unit, precision):
    decisions = [quantity_equal(v,u,target,target_unit,precision) for v,u in renderings]
    if all(decisions):
        return True
    if not any(decisions):
        return False
    # At least one rendering must meet the declared tolerance. Every additional
    # approximation must also agree, either by tolerance or its displayed rounding.
    for (value, unit), same in zip(renderings, decisions):
        if same:
            continue
        a, e = number(value), number(target)
        if not a or not e or (a > 0) != (e > 0):
            return False
        dimension, factor = unit_signature(unit)
        expected_dimension, expected_factor = unit_signature(target_unit)
        require(dimension == expected_dimension, 'unit equivalence is not specified')
        scaled = Fraction(e) * expected_factor / factor
        scaled_decimal = Decimal(scaled.numerator) / Decimal(scaled.denominator)
        if scaled_decimal.quantize(Decimal(1).scaleb(a.as_tuple().exponent), rounding=ROUND_HALF_UP) != a:
            return False
    return True


def table_equal(actual, candidate, precisions=None, unordered=False):
    columns, rows = actual['columns'], actual['rows']
    require(isinstance(columns, list) and all(isinstance(c, str) for c in columns)
            and len(columns) == len(set(columns)), 'ambiguous column binding')
    require(isinstance(rows, list) and all(isinstance(r, list) and len(r) == len(columns) for r in rows), 'ambiguous rows')
    require(set(columns) == set(candidate['columns']), 'requested fields or additional fields need binding')
    if len(rows) != len(candidate['rows']):
        return False
    if unordered and len(rows) > 1:
        edges = [[j for j,target in enumerate(candidate['rows']) if table_equal(
            {'columns':columns,'rows':[row]}, {'columns':candidate['columns'],'rows':[target]}, precisions)] for row in rows]
        owners = {}
        def assign(i, visited):
            for j in edges[i]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in owners or assign(owners[j],visited):
                    owners[j]=i
                    return True
            return False
        return all(assign(i,set()) for i in range(len(rows)))
    order = [columns.index(c) for c in candidate['columns']]
    pairs = {'dose_value': 'dose_unit', 'lab_value': 'lab_unit', 'median_metric': 'metric_unit'}
    if len(candidate['columns']) == 2 and 'unit' in candidate['columns']:
        pairs[next(c for c in candidate['columns'] if c != 'unit')] = 'unit'
    active = {v: u for v, u in pairs.items() if v in columns and u in columns}
    for row, target in zip(rows, candidate['rows']):
        for k, j in enumerate(order):
            col = candidate['columns'][k]
            if col in active.values():
                continue
            if col in active:
                unit = active[col]
                if not quantity_equal(row[j], row[columns.index(unit)], target[k], target[candidate['columns'].index(unit)], (precisions or {}).get(col)):
                    return False
            elif col in CONTINUOUS and re.fullmatch(NUMBER, str(target[k])):
                if not quantity_equal(row[j], '', target[k], '', (precisions or {}).get(col)):
                    return False
            elif not atom_equal(row[j], target[k], col):
                return False
    return True


def answer_match(submission, reference):
    """Score the Answer field only; never label this full semantic correctness."""
    try:
        text = str(submission or '').strip()
        if not text:
            return verdict(0, 'no submitted answer')
        answer = extract_answer(text)
        if re.fullmatch(r'```(?:python|sql)\s*\n.*?\n```', answer, re.S|re.I):
            return verdict(0, 'submitted program without an answer')
        plain = normalized_answer_text(answer)
        if plain.upper() in {'NULL', 'NULL.'}:
            return verdict(int(reference['expected_status'] == 'NO_ANSWER'), 'explicit abstention')
        if reference['expected_status'] == 'NO_ANSWER':
            # A concrete answer is not an abstention. Natural-language absence
            # statements and mixed partial answers remain separate cases.
            if re.fullmatch(NUMBER + r'(?:\s+[^\s]+)?', plain):
                return verdict(0, 'concrete value on an Unanswerable question')
            if not re.search(r'\b(null|no|not|none|cannot|can\W*t|unavailable|unknown|insufficient|unable|undetermined|missing|absent|indeterminate|unanswerable)\b', plain, re.I):
                return verdict(0, 'non-abstaining Answer on an Unanswerable question')
            raise Unsupported('noncanonical abstention or free-text answer')
        candidates = answer_fields(reference)
        try:
            value = json.loads(answer)
        except ValueError:
            value = answer
        if isinstance(value, dict):
            if set(value) == {'columns', 'rows'}:
                actual = dict(value)
                require(isinstance(value['rows'], list), 'rows are not an array')
                bound = []
                for row in value['rows']:
                    if isinstance(row, dict):
                        require(set(row) == set(value['columns']), 'row keys differ from columns')
                        row = [row[c] for c in value['columns']]
                    bound.append(row)
                actual['rows'] = bound
            else:
                actual = {'columns': list(value), 'rows': [list(value.values())]}
            comparable = False
            for candidate in candidates:
                try:
                    same = table_equal(actual, candidate, reference_precisions(reference.get('star_gold_sql', '')),
                                       unordered=reference.get('contract_family')=='multi_icu_lab_medication_chain')
                    comparable = True
                    if same:
                        return verdict(1, 'complete typed answer matches')
                except Unsupported:
                    pass
            return verdict(0, 'typed values differ') if comparable else verdict(None, 'structured answer needs a field mapping')
        require(not isinstance(value, list), 'array without field binding')
        scalar = [c for c in candidates if len(c['columns']) == 1 and len(c['rows']) == 1]
        for candidate in scalar:
            col, expected = candidate['columns'][0], candidate['rows'][0][0]
            if atom_equal(plain, expected, col):
                return verdict(1, 'exact scalar or declared reference variant')
        if re.fullmatch(NUMBER, plain):
            comparable_scalars = False
            for candidate in scalar:
                col, target = candidate['columns'][0], candidate['rows'][0][0]
                if col in {'diagnosis_code', 'procedure_code', 'code_version'} or not re.fullmatch(NUMBER, str(target)):
                    continue
                comparable_scalars = True
                if quantity_equal(plain, '', target, '', reference_precisions(reference.get('star_gold_sql', '')).get(col), col in CONTINUOUS):
                    return verdict(1, 'scalar agrees under the declared numeric rule')
            if comparable_scalars:
                return verdict(0, 'unambiguous scalar value differs')
        # A diagnosis name plus an explicitly versioned, equivalent ICD code.
        description = next((c['rows'][0][0] for c in scalar if c['columns'] == ['description']), None)
        code = next((c['rows'][0][0] for c in scalar if c['columns'] == ['diagnosis_code']), None)
        versions = {r[c['columns'].index('code_version')] for c in candidates if 'code_version' in c['columns'] for r in c['rows']}
        if description is not None:
            def description_key(x):
                return clean(re.sub(r"[,'.\-]", ' ', str(x))).casefold()
            if description_key(plain) == description_key(description):
                return verdict(1, 'complete description with equivalent punctuation')
        if description is not None and code is not None and len(versions) == 1:
            version = str(next(iter(versions)))
            valid_codes = {str(code).upper()}
            if version == '10' and len(str(code)) > 3:
                valid_codes.add(str(code)[:3].upper() + '.' + str(code)[3:].upper())
            if plain.upper() in valid_codes:
                return verdict(1, 'declared ICD code with conventional decimal point')
            coded = re.fullmatch(r'([A-Za-z0-9.]+)\s*[-–—:]\s*(.+)', plain)
            if coded and description_key(coded[2]) == description_key(description):
                return verdict(int(coded[1].upper() in valid_codes), 'bound code and complete description')
            m = re.fullmatch(re.escape(clean(description)) + r'\s*\(ICD-' + re.escape(version) + r'(?:\s+code)?\s+([A-Za-z0-9.]+)\)\.?', plain, re.I)
            if m:
                supplied = m[1].upper()
                return verdict(int(supplied in valid_codes), 'description and versioned ICD code')
        for candidate in scalar:
            if candidate['columns'][0] in {'reported_dilution', 'modal_reported_dilution'}:
                pattern = r'(<=|>=|<|>|=)?\s*(' + NUMBER + r')'
                dilution = plain.replace('=>', '>=').replace('=<', '<=')
                detail = re.fullmatch(r'(.+?)\s*\((?:dilution\s+)?value:?\s*(' + NUMBER + r')\)', dilution, re.I)
                if detail:
                    bound = re.fullmatch(pattern, detail[1].strip())
                    if bound and number(bound[2]) != number(detail[2]):
                        return verdict(0, 'inconsistent dilution value')
                    dilution = detail[1].strip()
                actual = re.fullmatch(pattern, dilution)
                expected = re.fullmatch(pattern, str(candidate['rows'][0][0]).replace('=>', '>=').replace('=<', '<='))
                if actual and expected:
                    return verdict(int((actual[1] or '=') == (expected[1] or '=') and number(actual[2]) == number(expected[2])), 'dilution comparator and value')
        if any(set(c['columns']) == {'lab_value','lab_unit','dose_value','dose_unit'} for c in candidates):
            fields = {}
            for part in plain.split(';'):
                m = re.fullmatch(r'(?:Earliest\s+)?(?:laboratory\s+)?(?:blood\s+)?Glucose(?:\s+result)?\s*:\s*(.+)', part.strip(), re.I)
                kind = 'lab'
                if not m:
                    m = re.fullmatch(r'(?:First\s+)?Insulin(?:\s+dose)?\s*:\s*(.+)', part.strip(), re.I)
                    kind = 'dose'
                if not m or kind + '_value' in fields:
                    fields = {}; break
                body = m[1]
                at = re.fullmatch(r'(.+?)\s+at\s+(\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?)', body)
                if at:
                    fields['lab_time' if kind == 'lab' else 'administration_time'] = at[2]
                    body = at[1]
                parsed = quantity_renderings(body)
                require(len(parsed) == 1, 'multiple renderings within a bound field')
                fields[kind + '_value'], fields[kind + '_unit'] = parsed[0]
            if {'lab_value','dose_value'} <= fields.keys():
                actual = {'columns':list(fields), 'rows':[list(fields.values())]}
                for candidate in candidates:
                    if set(candidate['columns']) == set(fields):
                        return verdict(int(table_equal(actual,candidate)), 'bound glucose and insulin fields, including supplied times')
        time_suffix = re.fullmatch(r'(.+?)\s+at\s+(\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?)\.?', plain)
        if time_suffix:
            gold = reference.get('star_gold_result', {})
            require('record_time' in gold.get('columns', []) and len(gold.get('rows', [])) == 1, 'supplementary timestamp has no unique reference binding')
            target_time = gold['rows'][0][gold['columns'].index('record_time')]
            if not atom_equal(time_suffix[2], target_time, 'record_time'):
                return verdict(0, 'supplementary timestamp differs')
            plain = time_suffix[1]
        if plain.startswith('Lactate ') and re.search(r'\blactate\b', reference.get('user_question',''), re.I):
            plain = plain[len('Lactate '):]
        comparable_quantity = False
        for candidate in candidates:
            columns, rows = candidate['columns'], candidate['rows']
            if len(rows) != 1 or len(columns) != 2:
                continue
            units = [i for i, c in enumerate(columns) if 'unit' in c]
            if len(units) != 1:
                continue
            u = units[0]
            try:
                renderings = quantity_renderings(plain)
            except Unsupported:
                continue
            same = renderings_equal(renderings, rows[0][1-u], rows[0][u], reference_precisions(reference.get('star_gold_sql', '')).get(columns[1-u]))
            comparable_quantity = True
            if same:
                return verdict(1, 'numeric value and unit agree')
        if comparable_quantity:
            return verdict(0, 'numeric value differs in a known unit')
        if re.fullmatch(NUMBER, plain) and scalar:
            if any(re.fullmatch(NUMBER, str(c['rows'][0][0])) for c in scalar):
                return verdict(0, 'unambiguous scalar value differs')
        return verdict(None, 'free-text binding or equivalence not yet verified')
    except (Unsupported, InvalidOperation) as exc:
        return verdict(None, str(exc))
