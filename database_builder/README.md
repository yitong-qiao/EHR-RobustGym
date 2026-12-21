# Prepare the database

Obtain authorized access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/)
and download the hospital and ICU CSV files. Keep the original layout:

```text
data/
  mimic-iv-3.1/
    hosp/
    icu/
  mimic_iv_star.duckdb    # Created by the converter
```

Run from the `EHR-RobustGym/` directory. Conversion uses DuckDB 1.4.5 in a separate
environment; evaluation uses 1.5.6 to read the database.

```bash
python3.12 -m venv .venv-builder
.venv-builder/bin/python -m pip install -r database_builder/requirements.txt

.venv-builder/bin/python database_builder/build_transformed_duckdb.py \
  --source-csv-root ./data/mimic-iv-3.1 \
  --source-schema database_builder/schema_mapping/mimic_iv_3_1_source_schema.yaml \
  --mapping database_builder/schema_mapping/mimic_iv_3_1_star_mapping.yaml \
  --output-database ./data/mimic_iv_star.duckdb
```

The mapping creates 31 tables, preserving source columns and types and adding
the derived admission-age column. Evaluation opens the database read-only.
Continue with [the examples](../examples/README.md).
