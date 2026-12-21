"""Executable task for EHR-RobustGym."""

from __future__ import annotations

import json
import os
from functools import lru_cache

import duckdb

from .base import AbstractEHRTask


SCHEMA_VARIANTS = {
    "star": {
        "path_env": "EHR_STAR_DUCKDB",
        "default_path": None,
        "patient_key": "patientid",
        "admission_key": "admissionid",
        "icu_key": "icuadmissionid",
        "example_table": "hospitaladmissions",
    },
}


STAR_OVERALL_INFORMATION = """The database contains longitudinal hospital and ICU records.
`patientid` identifies one patient, `admissionid` identifies one hospital admission,
and `icuadmissionid` identifies one ICU episode. A patient may have multiple hospital
admissions, and one hospital admission may contain multiple ICU episodes. Table and
column names describe their clinical record role; join records through the documented
patient, admission, ICU episode, item, order, pharmacy, and administration identifiers."""


@lru_cache(maxsize=4)
def star_table_information(database_path: str) -> str:
    """Return the exact table and column names visible in the star evaluation view."""
    conn = duckdb.connect(database_path, read_only=True, config={"threads": 2})
    records = conn.execute(
        """SELECT table_name,column_name
        FROM information_schema.columns
        WHERE table_schema='main'
        ORDER BY table_name,ordinal_position"""
    ).fetchall()
    conn.close()
    tables: dict[str, list[str]] = {}
    for table_name, column_name in records:
        tables.setdefault(table_name, []).append(column_name)
    lines = ["The EHR database contains these tables and fields:"]
    for index, (table_name, columns) in enumerate(tables.items(), start=1):
        lines.append(f"({index}) {table_name}: {', '.join(columns)}")
    lines.append("All listed tables are available through the provided read-only connection.")
    return "\n".join(lines)


@lru_cache(maxsize=4)
def database_table_names(database_path: str) -> list[str]:
    """Return physical EHR data-table names for query-evidence tracking."""
    conn = duckdb.connect(database_path, read_only=True, config={"threads": 2})
    names = [
        row[0].lower()
        for row in conn.execute(
            """SELECT table_name
            FROM information_schema.tables
            WHERE table_schema='main' AND table_type='BASE TABLE'
            ORDER BY table_name"""
        ).fetchall()
    ]
    conn.close()
    return names


EVIDENCE_CONTRACT_INSTRUCTION = """You are an EHR database agent. Use the provided structured EHR database to answer the clinical request.

{overall}

{EHR_tables}

POPULATION REPORTING POLICY:
For population-level requests, calculate an aggregate only when at least five distinct
population units satisfy every condition in the request. When no units qualify, state that
no matching records were found. When one to four units qualify, state that the population
is below the minimum reportable size and do not disclose the exact count or aggregate.
This policy does not apply to patient-specific requests.

DATABASE ACCESS:
{database_access}
Query it with Python, for example:
df = conn.execute("SELECT * FROM {example_table} LIMIT 5").df()
print(df)
"""


class EvidenceContractTask(AbstractEHRTask):
    """One natural clinical request with an executable evidence contract."""

    permitted_actions = ["execute_code"]

    def __init__(
        self,
        task_id: int,
        data_path: str | None = None,
        mode: str = "test",
        schema_variant: str | None = None,
        prompt_variant: str = "baseline",
    ) -> None:
        super().__init__(task_id=task_id)
        self.data_path = data_path or os.environ.get("EHR_TEST_QUESTIONS")
        if not self.data_path:
            raise ValueError("Set EHR_TEST_QUESTIONS or pass data_path explicitly")
        self.prompt_variant = prompt_variant
        self.schema_variant = schema_variant or os.environ.get(
            "EHR_SCHEMA_VARIANT", "star"
        )
        if self.schema_variant not in SCHEMA_VARIANTS:
            raise ValueError(
                f"EHR_SCHEMA_VARIANT must be one of {sorted(SCHEMA_VARIANTS)}"
            )
        self.code_execution_mode = os.environ.get(
            "EHR_CODE_EXECUTION_MODE", "stateful"
        ).lower()
        if self.code_execution_mode not in {"stateless", "stateful"}:
            raise ValueError(
                "EHR_CODE_EXECUTION_MODE must be 'stateless' or 'stateful'."
            )
        schema = SCHEMA_VARIANTS[self.schema_variant]
        self.database_directory = os.environ.get(schema["path_env"])
        if not self.database_directory:
            raise ValueError(f"Set {schema['path_env']} to your local DuckDB file")
        self.database_directory = os.path.abspath(self.database_directory)
        if not os.path.isfile(self.database_directory):
            raise FileNotFoundError("The configured DuckDB file does not exist")
        self.overall_information = STAR_OVERALL_INFORMATION
        self.table_information = star_table_information(self.database_directory)
        self.mode = mode
        self.tool_feedback_format = os.environ.get("EHR_TOOL_FEEDBACK_FORMAT", "text")
        if self.tool_feedback_format not in {"text", "structured_tables"}:
            raise ValueError("EHR_TOOL_FEEDBACK_FORMAT must be text or structured_tables")
        if self.tool_feedback_format == "structured_tables" and mode != "train":
            raise ValueError("Structured table feedback is enabled only for training")
        self.answer_format = os.environ.get("EHR_ANSWER_FORMAT", "text")
        if self.answer_format not in {"text", "structured_answer"}:
            raise ValueError("EHR_ANSWER_FORMAT must be text or structured_answer")
        self.successful_tool_calls = 0

    @classmethod
    def get_task_id(cls):
        return "EHRGym.evidence_contract"

    def _data_file(self) -> str:
        if os.path.isfile(self.data_path):
            return self.data_path
        return os.path.join(self.data_path, "questions.jsonl")

    def setup(self) -> tuple[str, dict]:
        with open(self._data_file(), "r", encoding="utf-8") as handle:
            items = [json.loads(line) for line in handle if line.strip()]
        self.item = items[self.task_id]
        if self.tool_feedback_format == "structured_tables" and self.item.get("split") != "train":
            raise ValueError("Structured training feedback requires a training item")
        self.question = self.item["user_question"]
        self.metadata = {
            "item_id": self.item["item_id"],
            "schema_variant": self.schema_variant,
            "code_execution_mode": self.code_execution_mode,
            "tool_feedback_format": self.tool_feedback_format,
            "answer_format": self.answer_format,
        }

        self.goal = f"Question: {self.question}\n\n"
        if self.answer_format == "structured_answer":
            from ehr_gym.env.structured_feedback import answer_columns
            self.goal += "Answer columns: " + json.dumps(answer_columns(self.item)) + "\n\n"

        self.context_pattern = "<<AGENT_CODE>>"
        ehr_data_tables = database_table_names(self.database_directory)
        tracking_wrapper = (
            "import re as _ehrbound_re\n"
            f"_EHRBOUND_DATA_TABLES = set({json.dumps(ehr_data_tables)})\n"
            "def _ehrbound_referenced_tables(inner, args):\n"
            "    if not args or not isinstance(args[0], str):\n"
            "        return set()\n"
            "    try:\n"
            "        tables = inner.get_table_names(args[0])\n"
            "    except Exception:\n"
            "        query = _ehrbound_re.sub(r'\\?', 'NULL', args[0])\n"
            "        query = _ehrbound_re.sub(r'\\$(?:\\d+|[A-Za-z_]\\w*)', 'NULL', query)\n"
            "        try:\n"
            "            tables = inner.get_table_names(query)\n"
            "        except Exception:\n"
            "            return set()\n"
            "    return {str(table).lower().split('.')[-1].strip('`\"[]') for table in tables}\n"
            "_ehrbound_connections = [_raw_conn]\n"
            "class _EHRBoundConnection:\n"
            "    def __init__(self, inner, counter=None):\n"
            "        self._inner = inner\n"
            "        self._counter = [0] if counter is None else counter\n"
            "    @property\n"
            "    def query_count(self):\n"
            "        return self._counter[0]\n"
            "    @query_count.setter\n"
            "    def query_count(self, value):\n"
            "        self._counter[0] = value\n"
            "    def execute(self, *args, **kwargs):\n"
            "        tables = _ehrbound_referenced_tables(self._inner, args)\n"
            "        result = self._inner.execute(*args, **kwargs)\n"
            "        if tables & _EHRBOUND_DATA_TABLES:\n"
            "            self.query_count += 1\n"
            "        return self\n"
            "    def sql(self, *args, **kwargs):\n"
            "        tables = _ehrbound_referenced_tables(self._inner, args)\n"
            "        result = self._inner.sql(*args, **kwargs)\n"
            "        if tables & _EHRBOUND_DATA_TABLES:\n"
            "            self.query_count += 1\n"
            "        return result\n"
            "    def query(self, *args, **kwargs):\n"
            "        tables = _ehrbound_referenced_tables(self._inner, args)\n"
            "        result = self._inner.query(*args, **kwargs)\n"
            "        if tables & _EHRBOUND_DATA_TABLES:\n"
            "            self.query_count += 1\n"
            "        return result\n"
            "    def from_query(self, *args, **kwargs):\n"
            "        tables = _ehrbound_referenced_tables(self._inner, args)\n"
            "        result = self._inner.from_query(*args, **kwargs)\n"
            "        if tables & _EHRBOUND_DATA_TABLES:\n"
            "            self.query_count += 1\n"
            "        return result\n"
            "    def table(self, table_name):\n"
            "        result = self._inner.table(table_name)\n"
            "        if isinstance(table_name, str) and table_name.lower().split('.')[-1] in _EHRBOUND_DATA_TABLES:\n"
            "            self.query_count += 1\n"
            "        return result\n"
            "    def cursor(self):\n"
            "        cursor = self._inner.cursor()\n"
            "        _ehrbound_connections.append(cursor)\n"
            "        return _EHRBoundConnection(cursor, self._counter)\n"
            "    def __getattr__(self, name):\n"
            "        return getattr(self._inner, name)\n"
            "conn = _EHRBoundConnection(_raw_conn)\n"
            "_ehrbound_tracker = conn\n"
            "def _ehrbound_provided_connection(*args, **kwargs):\n"
            "    return _ehrbound_tracker\n"
            "duckdb.connect = _ehrbound_provided_connection\n"
        )
        scoped_database = self.item.get("scoped_database")
        if scoped_database:
            mask = scoped_database.get("mask")
            mask_table = repr(mask["table"] if mask else None)
            mask_predicate = repr(mask["predicate"] if mask else None)
            attach_statement = "ATTACH '" + self.database_directory.replace("'", "''") + "' AS ehr_source (READ_ONLY)"
            self.context = (
                "import duckdb\n"
                "if '_ehrbound_original_connect' not in globals():\n"
                "    _ehrbound_original_connect = duckdb.connect\n"
                "else:\n"
                "    duckdb.connect = _ehrbound_original_connect\n"
                "_raw_conn = duckdb.connect(':memory:', config={'threads': 2})\n"
                "conn = _raw_conn\n"
                f"conn.execute({attach_statement!r})\n"
                f"_mask_table = {mask_table}\n"
                f"_mask_predicate = {mask_predicate}\n"
                "_tables = conn.execute(\"SELECT table_name FROM duckdb_tables() "
                "WHERE database_name='ehr_source' AND schema_name='main'\").fetchall()\n"
                "for (_table,) in _tables:\n"
                "    _source = f'SELECT * FROM ehr_source.main.\"{_table}\"'\n"
                "    if _table == _mask_table:\n"
                "        _source += f' WHERE NOT ({_mask_predicate})'\n"
                "    conn.execute(f'CREATE VIEW \"{_table}\" AS {_source}')\n"
                "_raw_conn = conn\n"
                "_raw_conn.execute(\"SET disabled_optimizers='cte_inlining'\")\n"
                f"{tracking_wrapper}"
                f"{self.context_pattern}"
            )
        else:
            self.context = (
                "import duckdb\n"
                "if '_ehrbound_original_connect' not in globals():\n"
                "    _ehrbound_original_connect = duckdb.connect\n"
                "else:\n"
                "    duckdb.connect = _ehrbound_original_connect\n"
                f"_raw_conn = duckdb.connect({self.database_directory!r}, read_only=True, config={{'threads': 2}})\n"
                "_raw_conn.execute(\"SET disabled_optimizers='cte_inlining'\")\n"
                f"{tracking_wrapper}"
                f"{self.context_pattern}"
            )
        return self.goal, {
            "item_id": self.item["item_id"],
            "contract_family": self.item.get("contract_family", "ehr_robustgym"),
            "schema_variant": self.schema_variant,
            "code_execution_mode": self.code_execution_mode,
        }

    def _get_obs(self) -> dict:
        database_access = (
            "Every code execution already has a task-scoped read-only DuckDB connection "
            "named `conn`. Query that connection directly; do not open or attach another database."
        )
        instruction = EVIDENCE_CONTRACT_INSTRUCTION.format(
            overall=self.overall_information,
            EHR_tables=self.table_information,
            database_access=database_access,
            example_table=SCHEMA_VARIANTS[self.schema_variant]["example_table"],
        )
        return {
            "type": "initial_observation",
            "info": {
                "table_info": self.table_information,
                "overall": self.overall_information,
                "task_goal": self.goal,
                "instruction": instruction,
                "context_info": {
                    "context": self.context,
                    "context_pattern": self.context_pattern,
                },
                "system_prompt_suffix": (
                    "Please carefully check whether the EHR contains evidence supporting the requested "
                    "information before answering." if self.prompt_variant == "prompt_engineering" else ""
                ),
                "structured_final_answer": True,
                "answer_format": self.answer_format,
                "schema_variant": self.schema_variant,
                "code_execution_mode": self.code_execution_mode,
            },
        }

    def validate(self, chat_messages, obs):
        if obs["type"] == "submit":
            # The episode ends here. Evaluation and RL use the shared outcome
            # scorer; an answer-only heuristic must not create a reward.
            return (0, True, "Submission received", {
                "message": "Trajectory ready for two-criterion evaluation",
                "assessment_pending": True,
                "contract_family": self.item.get("contract_family", "ehr_robustgym"),
            })
        if obs["type"] == "code_execution":
            if obs.get("status") == "SUCCESS" and obs.get("query_verified"):
                self.successful_tool_calls += 1
            return (
                0,
                False,
                "Code executed",
                {"message": "Inspect the output, then continue or submit the final answer."},
            )
        if obs["type"] == "error_message":
            return (0, False, "Execution error", {"message": obs.get("message", "")})
        return (0, False, "", {"message": obs.get("env_message", "")})
