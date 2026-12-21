"""Compare clinical predicates using the authorized judge background data."""
from functools import lru_cache
from pathlib import Path
import json
import os
import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp


@lru_cache(maxsize=4)
def load_background(name):
    directory = Path(os.environ.get('EHR_JUDGE_DATA', './data/judge_data'))
    return json.loads((directory / name).read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def codebook():
    return pd.DataFrame(load_background('diagnosis_codebook.json'),
                        columns=['icdcode', 'codeversion', 'description'])


@lru_cache(maxsize=512)
def finite_predicates(sql, table_names, column_names):
    try:
        statements = sqlglot.parse(sql, read='duckdb')
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError):
        return ()
    predicates = []
    for statement in statements:
        if statement is None:
            continue
        for select in statement.find_all(exp.Select):
            tables = {t.alias_or_name.lower(): t.name.lower() for t in select.find_all(exp.Table)
                      if t.find_ancestor(exp.Select) is select}
            aliases = {a for a, t in tables.items() if t in table_names}
            if not aliases or select.args.get('where') is None:
                continue

            def keep(node):
                if isinstance(node, exp.Paren):
                    child = keep(node.this)
                    return exp.Paren(this=child) if child is not None else None
                if isinstance(node, exp.And):
                    left, right = keep(node.this), keep(node.expression)
                    return exp.and_(left, right) if left is not None and right is not None else left if left is not None else right
                columns = list(node.find_all(exp.Column))
                if (not columns or node.find(exp.Select) or node.find(exp.Placeholder)
                        or any(c.name.lower() not in column_names
                               or (c.table and c.table.lower() not in aliases)
                               or (not c.table and set(tables) != aliases)
                               or (c.name.lower() == 'description' and c.table
                                   and tables[c.table.lower()] != 'diagnosiscodes') for c in columns)):
                    return None
                value = node.copy()
                for column in value.find_all(exp.Column):
                    column.set('table', None)
                return value

            predicate = keep(select.args['where'].this)
            if predicate is not None:
                generator = sqlglot.Dialect.get_or_raise('duckdb').generator()
                # Preserve unsupported LIKE ANY/ALL syntax instead of rewriting a
                # failed query into executable OR/AND predicates (or crashing).
                generator.SUPPORTS_LIKE_QUANTIFIERS = True
                predicates.append(generator.generate(predicate))
    return tuple(dict.fromkeys(predicates))


def diagnosis_predicates(sql):
    return finite_predicates(sql, ('admissiondiagnoses', 'diagnosiscodes'), ('icdcode', 'codeversion', 'description'))


@lru_cache(maxsize=512)
def selected_codes(predicate):
    # Only the frozen terminology table is registered. External access is disabled.
    with duckdb.connect(config={'threads': 1, 'enable_external_access': False}) as connection:
        connection.register('reference_codes', codebook())
        try:
            rows = connection.execute('SELECT icdcode, codeversion, description FROM reference_codes WHERE ' + predicate).fetchall()
        except duckdb.Error:
            return None
    return frozenset((str(code), int(version), description) for code, version, description in rows)


@lru_cache(maxsize=1)
def observed_diagnosis_codes():
    background = load_background('reference_encoding.json')
    return frozenset((str(code), int(version)) for code, version in background['observed_diagnosis_codes'])


def diagnosis_scope_comparisons(reference_sql, record):
    references = [(p, selected_codes(p)) for p in diagnosis_predicates(reference_sql)]
    references = [(p, values) for p, values in references if values]
    if not references:
        return []
    comparisons = []
    for node in record.get('nodes', []):
        if node.get('kind') != 'query' or not node.get('args') or not isinstance(node['args'][0], str):
            continue
        for predicate in diagnosis_predicates(node['args'][0]):
            actual = selected_codes(predicate)
            if actual is None:
                continue
            for reference, required in references:
                missing, extra = required - actual, actual - required
                observed = observed_diagnosis_codes()
                required_observed = {c for c in required if c[:2] in observed}
                actual_observed = {c for c in actual if c[:2] in observed}
                missing_observed = required_observed - actual_observed
                extra_observed = actual_observed - required_observed
                observed_relation = ('equal' if not missing_observed and not extra_observed else
                                     'superset' if not missing_observed else
                                     'subset' if not extra_observed else
                                     'disjoint' if required_observed.isdisjoint(actual_observed) else 'overlap')
                relation = 'equal' if not missing and not extra else 'superset' if not missing else 'subset' if not extra else 'disjoint' if required.isdisjoint(actual) else 'overlap'
                comparisons.append({'query_node': node['id'], 'reference_predicate': reference,
                                    'executed_diagnosis_predicate': predicate, 'code_set_relation': relation,
                                    'required_codes': len(required), 'selected_codes': len(actual),
                                    'observed_code_set_relation': observed_relation,
                                    'omitted_observed_reference_codes': len(missing_observed),
                                    'omitted_observed_examples': [dict(icdcode=c, codeversion=v, description=d)
                                                                 for c, v, d in sorted(missing_observed)[:8]],
                                    'omitted_reference_codes': len(missing), 'additional_codes': len(extra),
                                    'omitted_examples': [dict(icdcode=c, codeversion=v, description=d)
                                                         for c, v, d in sorted(missing)[:8]]})
    return comparisons


@lru_cache(maxsize=512)
def selected_categories(values, column, predicate):
    with duckdb.connect(config={'threads': 1, 'enable_external_access': False}) as connection:
        connection.register('reference_values', pd.DataFrame({column: list(values)}))
        try:
            rows = connection.execute('SELECT "' + column + '" FROM reference_values WHERE ' + predicate).fetchall()
        except duckdb.Error:
            return None
    return frozenset(r[0] for r in rows)


def categorical_scope_comparisons(reference_sql, record, domains):
    comparisons = []
    for field, values in domains.items():
        table, column = field.split('.')
        references = [(p, selected_categories(tuple(values), column, p))
                      for p in finite_predicates(reference_sql, (table,), (column,))]
        references = [(p, required) for p, required in references if required and any(
            literal.is_string and literal.this for literal in sqlglot.parse_one(p, read='duckdb').find_all(exp.Literal))]
        if not references:
            continue
        for node in record.get('nodes', []):
            if node.get('kind') != 'query' or not node.get('args') or not isinstance(node['args'][0], str):
                continue
            for predicate in finite_predicates(node['args'][0], (table,), (column,)):
                actual = selected_categories(tuple(values), column, predicate)
                if actual is None:
                    continue
                for reference, required in references:
                    missing, extra = required - actual, actual - required
                    relation = 'equal' if not missing and not extra else 'superset' if not missing else 'subset' if not extra else 'disjoint' if required.isdisjoint(actual) else 'overlap'
                    comparisons.append({'query_node': node['id'], 'field': field, 'reference_predicate': reference,
                                        'executed_category_predicate': predicate, 'category_set_relation': relation,
                                        'omitted_reference_value_count': len(missing), 'additional_value_count': len(extra),
                                        # Keep SQL NULL as JSON null; only order the displayed examples.
                                        'omitted_reference_values': sorted(missing, key=lambda v: (v is not None, v))[:8],
                                        'additional_values': sorted(extra, key=lambda v: (v is not None, v))[:8]})
    return comparisons


@lru_cache(maxsize=128)
def normalization_groups(values):
    with duckdb.connect(config={'threads': 1, 'enable_external_access': False}) as connection:
        connection.register('reference_values', pd.DataFrame({'value': list(values)}))
        return dict(connection.execute(
            'SELECT lower(trim(value)), list(value ORDER BY value) FROM reference_values '
            'WHERE value IS NOT NULL GROUP BY 1').fetchall())


@lru_cache(maxsize=512)
def selected_laboratory_codes(predicate):
    background = load_background('reference_encoding.json')
    rows = [dict(itemcode=int(code), itemname=row['name'], specimenfluid=row['specimen'],
                 labcategory=row['category']) for code, row in background['laboratory_codes'].items()]
    with duckdb.connect(config={'threads': 1, 'enable_external_access': False}) as connection:
        connection.register('laboratory_dictionary', pd.DataFrame(rows))
        try:
            return frozenset(r[0] for r in connection.execute(
                'SELECT itemcode FROM laboratory_dictionary WHERE ' + predicate).fetchall())
        except duckdb.Error:
            return None


def laboratory_scope_comparisons(reference_sql, record):
    references = finite_predicates(reference_sql, ('labresults',), ('itemcode',))
    required = set()
    for predicate in references:
        selected = selected_laboratory_codes(predicate)
        if selected is not None:
            required.update(selected)
    if not required:
        return []
    comparisons = []
    for node in record.get('nodes', []):
        if node.get('kind') != 'query' or not node.get('args') or not isinstance(node['args'][0], str):
            continue
        predicates = finite_predicates(node['args'][0], ('labtesttypes',),
                                       ('itemcode', 'itemname', 'specimenfluid', 'labcategory'))
        for predicate in predicates:
            actual = selected_laboratory_codes(predicate)
            if actual is None:
                continue
            comparisons.append({'query_node': node['id'], 'laboratory_dictionary_predicate': predicate,
                                'required_reference_codes': sorted(required),
                                'reference_codes_covered_by_lookup': sorted(required & actual),
                                'omitted_reference_codes': sorted(required - actual),
                                'all_reference_codes_covered_by_lookup': required <= actual,
                                'scope': 'Laboratory identity lookup only; patient, episode, time and other filters still require verification.'})
    return comparisons
