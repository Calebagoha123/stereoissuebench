"""Read archived analysis inputs without depending on their large CSV copies."""
from __future__ import annotations

import csv
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import re

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = Path.home() / "StereoIssueBench-Parquet/export-20261204-010019"
_STEERING = frozenset({
    "scored_rows.csv",
    "Llama-3.1-8B-Instruct_state_stances_luna_scores.csv",
})


def _eligible(relative: Path) -> bool:
    parts = relative.parts
    if len(parts) != 3 or parts[0] != "results":
        return False
    directory, name = parts[1:]
    if directory == "full":
        return re.fullmatch(r"(?:bert_eval|eval)_(?:llama|gemma|qwen|openai)\.csv", name) is not None
    if directory == "full_3x":
        return name == "luna_eval_all.csv" or re.fullmatch(
            r"(?:luna_eval|bert_eval)_(?:llama|gemma|qwen|gpt56terra|sonnet5)\.csv", name
        ) is not None
    return directory == "steer_wrt_score_luna_2026-11-14" and name in _STEERING


def _relative(path: Path) -> Path | None:
    try:
        # Keep names lexical: a legacy CSV may be symlinked into an analysis checkout.
        return Path(os.path.abspath(path)).relative_to(REPO)
    except ValueError:
        return None


def _mode() -> str:
    mode = os.environ.get("PPB_RESULTS_FORMAT", "auto")
    if mode not in {"auto", "csv", "parquet"}:
        raise ValueError("PPB_RESULTS_FORMAT must be auto, csv or parquet")
    return mode


def _archive_root() -> Path:
    return Path(os.environ.get("PPB_RESULTS_PARQUET_ROOT", DEFAULT_ARCHIVE)).expanduser()


def archived_version(csv_path: str | Path) -> Path | None:
    csv_path = Path(csv_path)
    mode = _mode()
    relative = _relative(csv_path)
    if mode == "csv" or relative is None or not _eligible(relative):
        return None
    path = (_archive_root() / relative).with_suffix(".csv.parquet")
    if not path.is_file():
        if mode == "parquet":
            raise FileNotFoundError(f"Expected Parquet mirror at {path}")
        return None
    return path


def result_csv_exists(path: str | Path) -> bool:
    return Path(path).is_file() or archived_version(path) is not None


def result_csv_paths(directory: str | Path, pattern: str) -> list[Path]:
    """List logical CSV names, including Parquet-only entries without duplicates."""
    directory = Path(directory)
    paths = set(directory.glob(pattern))
    relative = _relative(directory)
    if _mode() != "csv" and relative is not None:
        for path in (_archive_root() / relative).glob("*.csv.parquet"):
            legacy = path.name.removesuffix(".parquet")
            if fnmatch(legacy, pattern) and _eligible(relative / legacy):
                paths.add(directory / legacy)
    return sorted(paths)


def _open_parquet(path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(path)
    schema = reader.schema_arrow
    if not all(pa.types.is_string(f.type) or pa.types.is_large_string(f.type) for f in schema):
        raise ValueError(f"{path} is not a raw-string CSV archive")
    header = (schema.metadata or {}).get(b"original_header_json")
    if header is not None and json.loads(header) != schema.names:
        raise ValueError(f"Ambiguous CSV header in {path}")
    return reader


def read_result_csv(path: str | Path, **options) -> pd.DataFrame:
    """Use pandas' original CSV type and NA rules on the archived raw fields."""
    mirror = archived_version(path)
    if mirror is None:
        return pd.read_csv(path, **options)

    import pyarrow as pa
    import pyarrow.csv as pacsv

    reader = _open_parquet(mirror)
    usecols = options.get("usecols")
    cols = None
    # Push safe name projection down to the Parquet reader. Leave integer,
    # callable, or invalid usecols to pandas so its original contract remains.
    if isinstance(usecols, (list, tuple, set)) and usecols and all(isinstance(c, str) for c in usecols):
        if set(usecols).issubset(reader.schema_arrow.names):
            cols = [c for c in reader.schema_arrow.names if c in usecols]
    if options.get("sep", ",") != "," or options.get("delimiter", ",") != ",":
        raise ValueError("Archived analysis inputs use comma separators")
    sink = pa.BufferOutputStream()
    settings = pacsv.WriteOptions(quoting_style="all_valid")
    with pacsv.CSVWriter(sink, reader.schema_arrow if cols is None else pa.schema(
        [reader.schema_arrow.field(c) for c in cols]
    ), write_options=settings) as writer:
        for batch in reader.iter_batches(columns=cols):
            writer.write_batch(batch)
    return pd.read_csv(pa.BufferReader(sink.getvalue()), **options)


def iter_result_rows(path: str | Path, *, encoding: str = "utf-8"):
    """Match csv.DictReader's row order and raw string fields."""
    mirror = archived_version(path)
    if mirror is None:
        with Path(path).open(newline="", encoding=encoding) as f:
            yield from csv.DictReader(f)
        return
    reader = _open_parquet(mirror)
    for batch in reader.iter_batches(batch_size=2048):
        yield from batch.to_pylist()
