"""Answer columns and structured table feedback for EHR tasks."""
import builtins
from datetime import date, datetime, time
from decimal import Decimal
import json
import math
import sys

import pandas as pd


TABLE_ROW_LIMIT = 200
AUXILIARY_ANSWER_COLUMNS = {'population_record_count','patient_count','admission_count','icu_episode_count'}
STRUCTURED_ANSWER_LINE = 'Answer: <NULL or a JSON object with "columns" and "rows">'
STRUCTURED_ANSWER_INSTRUCTION = (
    'For a JSON answer, use exactly the answer columns listed with the question and '
    'one record per row. Each row may be an array in column order or an object '
    'keyed by the listed column names. Put values in their corresponding fields; use numbers for '
    'numeric values, ISO dates or timestamps for times, and recorded text and units '
    'for other fields. Put explanations only in Reasoning.'
)


def answer_columns(reference):
    """Public response fields, identical for both members of a question pair."""
    return [c for c in reference['expected_answer']['columns'] if c not in AUXILIARY_ANSWER_COLUMNS]


def table_value(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, 'ndim') and value.ndim > 0:
        return table_value(value.tolist())
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite': str(value)}
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [table_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): table_value(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)):
        return value
    # Unfamiliar Python objects remain text; they acquire no SQL provenance.
    return str(value)


def render_table(frame):
    """Completeness describes this DataFrame's display, never its SQL scope."""
    table = {
            'columns': [table_value(c) for c in frame.columns],
            'types': [str(t) for t in frame.dtypes],
            'rows': [[table_value(v) for v in row]
                     for row in frame.head(TABLE_ROW_LIMIT).itertuples(index=False, name=None)],
            'total_rows': len(frame),
            'all_rows_shown': len(frame) <= TABLE_ROW_LIMIT,
        }
    if not (isinstance(frame.index, pd.RangeIndex) and frame.index.start == 0
            and frame.index.step == 1 and frame.index.name is None):
        table['index_names'] = [table_value(v) for v in frame.index.names]
        table['index'] = [table_value(v) for v in frame.index[:TABLE_ROW_LIMIT]]
    return json.dumps({'table': table}, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def structured_print(*values, sep=' ', end='\n', file=None, flush=False):
    """Preserve ordinary print; render DataFrames sent to tool stdout as tables."""
    if file is None or file is sys.stdout:
        values = tuple(render_table(v) if isinstance(v, pd.DataFrame) else v for v in values)
    builtins.print(*values, sep=sep, end=end, file=file, flush=flush)
