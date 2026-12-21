#!/usr/bin/env python
"""Convert official MIMIC-IV 3.1 CSV files to the agent-facing DuckDB schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import yaml


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def csv_relation(csv_root: Path, table_name: str, source_schema: dict) -> str:
    entry = source_schema["tables"][table_name]
    path = csv_root / entry["source_file"]
    columns = ", ".join(
        f"{sql_string(column['name'])}: {sql_string(column['type'])}"
        for column in entry["columns"]
    )
    return (
        f"read_csv({sql_string(str(path))}, header = true, auto_detect = false, "
        f"delim = ',', quote = '\"', escape = '\"', "
        f"columns = {{{columns}}})"
    )


def build_query(
    source_table: str, entry: dict, csv_root: Path, source_schema: dict
) -> str:
    source_types = {
        column["name"]: column["type"]
        for column in source_schema["tables"][source_table]["columns"]
    }
    projections = [
        f"CAST(s.{quote_identifier(source)} AS {source_types[source]}) "
        f"AS {quote_identifier(target)}"
        for source, target in entry["columns"].items()
    ]
    for target, specification in entry.get("derived_columns", {}).items():
        projections.append(
            f"{specification['expression']} AS {quote_identifier(target)}"
        )
    joins = []
    for join in entry.get("joins", []):
        relation = csv_relation(csv_root, join["table"], source_schema)
        joins.append(
            f"{join.get('type', 'left').upper()} JOIN {relation} "
            f"AS {quote_identifier(join['alias'])} ON {join['on']}"
        )
    return (
        f"CREATE TABLE {quote_identifier(entry['target'])} AS\nSELECT\n    "
        + ",\n    ".join(projections)
        + f"\nFROM {csv_relation(csv_root, source_table, source_schema)} AS s\n"
        + "\n".join(joins)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv-root", required=True, type=Path)
    parser.add_argument("--source-schema", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--output-database", required=True, type=Path)
    args = parser.parse_args()

    if args.output_database.exists():
        raise SystemExit("Database already exists. Choose a new output path.")
    partial_database = args.output_database.with_name(args.output_database.name + ".partial")
    if partial_database.exists():
        raise SystemExit("An unfinished .partial file exists. Choose a new output path or remove it before retrying.")

    mapping = yaml.safe_load(args.mapping.read_text())
    source_schema = yaml.safe_load(args.source_schema.read_text())
    args.output_database.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(partial_database))
    try:
        connection.execute("SET preserve_insertion_order = true")
        for source_table, entry in mapping["tables"].items():
            connection.execute(build_query(
                source_table, entry, args.source_csv_root, source_schema
            ))
            connection.execute("CHECKPOINT")
            print(f"Built {entry['target']}", flush=True)
    finally:
        connection.close()
    partial_database.rename(args.output_database)
    print("Database ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, yaml.YAMLError, duckdb.Error) as error:
        raise SystemExit(
            f"Database conversion failed ({type(error).__name__}). "
            "Check the input files, schema mapping and output directory."
        ) from None
