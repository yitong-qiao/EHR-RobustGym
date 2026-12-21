"""Record DuckDB calls and result metadata without changing tool output.

These records describe execution, not evidence sufficiency. Unobserved results,
partial fetches and unsupported transformations never become complete evidence
merely because an event was recorded. No model-written certificate is accepted.
"""
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
import math
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROTOCOL = 'duckdb_execution_metadata'


def read_execution_record(path):
    """Recover committed events; an interrupted final write is not evidence."""
    with Path(path).open(encoding='utf-8') as stream:
        header = json.loads(stream.readline())
        if header not in ({'protocol': PROTOCOL}, {'protocol': 'duckdb_execution_graph'}):
            raise ValueError('unknown execution journal protocol')
        record = {**header, 'actions': [], 'nodes': []}
        for line in stream:
            if not line.endswith('\n'):
                break
            event = json.loads(line)
            target = record[event['collection']]
            value = event['value']
            index = value['id'] if event['collection'] == 'nodes' else value['index']
            if index == len(target):
                target.append(value)
            elif 0 <= index < len(target):
                target[index] = value
            else:
                raise ValueError('execution journal event gap')
    return record


def encode(value):
    """Preserve types, including distinctions lost in ordinary JSON/printing."""
    if value is None or type(value) in (str, bool, int):
        return value
    if value is pd.NA or value is pd.NaT:
        return {'type': 'pandas_missing'}
    if isinstance(value, (datetime, date, time)):
        return {'type': type(value).__name__, 'value': value.isoformat()}
    if isinstance(value, timedelta):
        return {'type': 'timedelta', 'days': value.days, 'seconds': value.seconds,
                'microseconds': value.microseconds}
    if isinstance(value, Decimal):
        return {'type': 'Decimal', 'value': str(value)}
    if isinstance(value, bytes):
        return {'type': 'bytes', 'value': value.hex()}
    if isinstance(value, float):
        return value if math.isfinite(value) else {'type': 'float', 'value': repr(value)}
    if type(value) in (list, tuple):
        return {'type': type(value).__name__, 'items': [encode(x) for x in value]}
    if type(value) is dict:
        return {'type': 'dict', 'items': [[encode(k), encode(v)] for k, v in value.items()]}
    if isinstance(value, np.ndarray):
        return {'type': 'ndarray', 'dtype': str(value.dtype), 'shape': list(value.shape),
                'values': encode(value.tolist())}
    if isinstance(value, pd.DataFrame):
        return {'type': 'DataFrame', 'columns': encode(list(value.columns)),
                'dtypes': [str(x) for x in value.dtypes],
                'index': encode(list(value.index)), 'index_names': encode(list(value.index.names)),
                'rows': [encode(row) for row in value.itertuples(index=False, name=None)]}
    if isinstance(value, pd.Series):
        return {'type': 'Series', 'name': encode(value.name), 'dtype': str(value.dtype),
                'index': encode(list(value.index)), 'values': encode(value.tolist())}
    if type(value).__module__.startswith('numpy') and getattr(value, 'ndim', None) == 0:
        return encode(value.item())
    raise TypeError('unrecorded value type: ' + type(value).__name__)


def decode(value):
    """Decode recorder values, without importing classes named by a payload."""
    if value is None or type(value) in (str, bool, int, float):
        return value
    if type(value) is not dict:
        raise ValueError('invalid recorded value')
    kind = value.get('type')
    if kind in ('list', 'tuple'):
        items = [decode(x) for x in value['items']]
        return items if kind == 'list' else tuple(items)
    if kind == 'dict':
        return {decode(k): decode(v) for k, v in value['items']}
    if kind == 'ndarray':
        return decode(value['values'])
    if kind in ('date', 'datetime', 'time', 'Timestamp'):
        return {'date': date, 'datetime': datetime, 'time': time,
                'Timestamp': pd.Timestamp}[kind].fromisoformat(value['value'])
    if kind == 'timedelta':
        return timedelta(days=value['days'], seconds=value['seconds'], microseconds=value['microseconds'])
    if kind == 'Decimal':
        return Decimal(value['value'])
    if kind == 'bytes':
        return bytes.fromhex(value['value'])
    if kind == 'float' and value['value'] in ('nan', 'inf', '-inf'):
        return float(value['value'])
    if kind == 'pandas_missing':
        return None
    raise ValueError('unsupported recorded value representation')


class ExecutionRecorder:
    def __init__(self, journal_path=None):
        self.actions = []
        self.nodes = []
        self.native_call_depth = 0
        self.journal_path = Path(journal_path) if journal_path is not None else None
        if self.journal_path is not None:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open('w', encoding='utf-8') as stream:
                stream.write(json.dumps({'protocol': PROTOCOL}) + '\n')
                stream.flush()
                os.fsync(stream.fileno())

    def persist(self, collection, value):
        if self.journal_path is not None:
            payload = json.dumps({'collection': collection, 'value': value}, allow_nan=False)
            with self.journal_path.open('a', encoding='utf-8') as stream:
                stream.write(payload + '\n')
                stream.flush()
                os.fsync(stream.fileno())

    def begin(self, code):
        self.actions.append({'index': len(self.actions), 'code': code,
                             'node_start': len(self.nodes)})
        self.persist('actions', self.actions[-1])

    def add(self, kind, parents=(), **fields):
        node = {'id': len(self.nodes), 'action': len(self.actions)-1,
                'kind': kind, 'parents': list(parents), **fields}
        self.nodes.append(node)
        return node

    def arguments(self, args, kwargs):
        def argument(x):
            if isinstance(x, RecordedDuckDB):
                return {'relation_node': x._node}
            if isinstance(x, np.ndarray) and x.ndim == 0:
                return encode(x.item())
            if isinstance(x, (pd.DataFrame, pd.Series, np.ndarray, list, tuple, dict)):
                return {'type': type(x).__name__, 'length': len(x), 'values_recorded': False}
            return encode(x)
        return {'args': [argument(x) for x in args],
                'kwargs': {k: argument(v) for k, v in kwargs.items()}}

    def finish(self, namespace, feedback, status):
        action = self.actions[-1]
        action.update(node_end=len(self.nodes), feedback=feedback, status=status)
        self.persist('actions', action)

    def export(self):
        # Detach from the recorder; caller-owned result objects cannot edit it.
        return json.loads(json.dumps({'protocol': PROTOCOL, 'actions': self.actions,
                                     'nodes': self.nodes}, allow_nan=False))


class RecordedDuckDB:
    """Forward calls exactly once, preserving connection cursor replacement."""
    def __init__(self, inner, recorder, node=None):
        self._inner = inner
        self._recorder = recorder
        self._node = node
        self._offset = 0

    def __getattr__(self, name):
        method = getattr(self._inner, name)
        if not callable(method):
            return method
        if name in {'get_table_names', 'interrupt', 'close'}:
            return method

        def call(*args, **kwargs):
            recorder = self._recorder
            fetch = name in {'fetchall', 'fetchone', 'fetchmany', 'df', 'fetchdf', 'fetch_df'}
            query = name in {'execute', 'sql', 'query', 'from_query', 'executemany', 'table'}
            connection_query = query and isinstance(self._inner, duckdb.DuckDBPyConnection)
            parents = [] if connection_query else [self._node] if self._node is not None else []
            parents += [x._node for x in (*args, *kwargs.values())
                        if isinstance(x, RecordedDuckDB) and x._node is not None]
            node = recorder.add('fetch' if fetch else 'query' if query else 'operation',
                                parents, method=name, status='started')
            try:
                node.update(recorder.arguments(args, kwargs))
            except (TypeError, ValueError) as error:
                node['capture_error'] = str(error)
            if fetch:
                description = self._inner.description
                node['columns'] = [d[0] for d in description] if description else []
                node['sql_types'] = [str(d[1]) for d in description] if description else []
                node['offset'] = self._offset
            # A failed execute invalidates the previous connection cursor too.
            if name in {'execute', 'executemany'}:
                self._node = node['id']
                self._offset = 0
            recorder.persist('nodes', node)
            try:
                try:
                    self._recorder.native_call_depth += 1
                    try:
                        result = method(*[x._inner if isinstance(x, RecordedDuckDB) else x for x in args],
                                        **{k: v._inner if isinstance(v, RecordedDuckDB) else v for k, v in kwargs.items()})
                    finally:
                        self._recorder.native_call_depth -= 1
                except BaseException as error:
                    node.update(status='failed', error_type=type(error).__name__)
                    raise
                node['status'] = 'returned'
                if result is self._inner:
                    return self
                if isinstance(result, (duckdb.DuckDBPyConnection, duckdb.DuckDBPyRelation)):
                    if isinstance(result, duckdb.DuckDBPyRelation):
                        node['relational_sql'] = result.sql_query()
                    return RecordedDuckDB(result, recorder, node['id'])
                if fetch:
                    count = (int(result is not None) if name == 'fetchone' else len(result))
                    node['returned_rows'] = count
                    node['remainder_exhausted'] = name in {'fetchall', 'df', 'fetchdf', 'fetch_df'} or count == 0
                    if name in {'df','fetchdf','fetch_df'} and node['offset'] != 0:
                        # DuckDB's DataFrame conversion after a row fetch can omit
                        # buffered rows. Its empty output is not an EOF certificate.
                        node['remainder_exhausted'] = False
                        node['capture_error'] = 'mixed row and DataFrame cursor consumption'
                    node['full_result_acquired'] = node['offset'] == 0 and node['remainder_exhausted']
                    # DuckDB relation methods can restart evaluation after exhaustion.
                    # Keep cursor-completeness metadata, without copying returned values.
                    self._offset = (self._offset + count) if isinstance(self._inner, duckdb.DuckDBPyConnection) and self._offset is not None and not node.get('capture_error') else None
                elif name.startswith(('fetch', 'arrow', 'to_arrow')):
                    self._offset = None
                    node['capture_error'] = 'fetch representation is not recorded'
                return result
            finally:
                recorder.persist('nodes', node)
        return call

    def __repr__(self):
        # A display is kept as an observation, not silently promoted to a fetch.
        return repr(self._inner)
