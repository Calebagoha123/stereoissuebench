"""Read frozen pilot inputs from the bulk Parquet archive."""
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = Path.home() / "StereoIssueBench-Parquet/export-20261204-010019"


def mirror(path):
    path = Path(path).resolve()
    root = Path(os.environ.get("PPB_RESULTS_PARQUET_ROOT", DEFAULT_ARCHIVE)).expanduser()
    if path.is_relative_to(ROOT):
        candidate = root / path.relative_to(ROOT).with_suffix(path.suffix + ".parquet")
        if candidate.is_file():
            return candidate
    return None


def read_records(path):
    archived = mirror(path)
    if archived:
        payloads = pq.read_table(archived, columns=["record_json"])["record_json"].to_pylist()
        return [json.loads(payload) for payload in payloads]
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_table(path, **csv_options):
    archived = mirror(path)
    if archived:
        # Archived CSV fields are strings. Apply the original CSV inference.
        import io
        rows = pd.read_parquet(archived)
        return pd.read_csv(io.StringIO(rows.to_csv(index=False)), **csv_options)
    return pd.read_csv(path, **csv_options)
