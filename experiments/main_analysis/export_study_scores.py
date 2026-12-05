"""Build validated study score partitions from the bulk and incremental Parquet archives."""
import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ordinary_grid import study_rows
from study_scores import ARMS, MODELS


def sources(snapshot, live):
    processed = Path("data/processed")
    queues = processed / "openrouter_batch"
    for arm, path in (
        ("ordinary", processed / "ordinary_main/glm_stance.sqlite.tables"),
        ("conservative", processed / "memory_policy/conservative/glm_stance.sqlite.tables"),
        ("ordinary", queues / "stance_lyceum_ordinary/scores.sqlite.tables"),
        (None, queues / "stance_lyceum_vm/scores.sqlite.tables"),
    ):
        yield snapshot / path / "scores.parquet", arm, "prompt_id"
    for queue in ("stance_original_50", "stance_ppb_surplus"):
        path = queues / queue / "glm_stance.sqlite.tables"
        yield snapshot / path / "items.parquet", None, "pid"
        for part in sorted((live / path / "items").glob("*.parquet")):
            yield part, None, "pid"


def export(snapshot, live, destination):
    ordinary = {r["prompt_id"]: r["cue_family"] for r in study_rows()}
    cued = {pid for pid, family in ordinary.items()
            if family not in {"Control", "Demographic name", "Political name"}}
    # The same stimulus IDs occur in every arm. Reuse them across partitions.
    ids = {pid: pid for pid in ordinary}
    scores = {(arm, model): {} for arm in ARMS for model in MODELS}
    for path, fixed_arm, id_column in sources(snapshot, live):
        file = pq.ParquetFile(path)
        decl = dict(json.loads(file.schema_arrow.metadata[b"sqlite_declarations"]))
        cols = ["model", id_column, "status", "score"]
        if fixed_arm is None:
            cols.append("arm")
        for batch in file.iter_batches(columns=cols):
            values = batch.to_pydict()
            for col in cols:
                if not decl[col]:
                    values[col] = [json.loads(x) if x is not None else None for x in values[col]]
            for i, status in enumerate(values["status"]):
                if status not in {"scored", "unratable"} and not (fixed_arm == "conservative" and status == "invalid"):
                    continue
                arm = fixed_arm or values["arm"][i]
                cell = scores[arm, values["model"][i]]
                pid = ids[values[id_column][i]]
                score = values["score"][i]
                if (status == "scored") != (score is not None) or (score is not None and not 0 <= score <= 100):
                    raise ValueError(f"Invalid score at {arm}, {pid}")
                if pid in cell and cell[pid] != (status, score):
                    raise ValueError(f"Conflicting score in {path} for {pid}")
                cell[pid] = (status, score)

    for (arm, model), cell in scores.items():
        expected = ordinary.keys() if arm == "ordinary" else cued
        if cell.keys() != expected:
            raise ValueError(f"{arm}/{model}: {len(expected-cell.keys())} missing, "
                             f"{len(cell.keys()-expected)} unexpected IDs")

    for (arm, model), cell in scores.items():
        keys = sorted(cell)
        table = pa.table({"model": [model] * len(keys), "prompt_id": keys,
                          "status": [cell[k][0] for k in keys],
                          "score": pa.array([cell[k][1] for k in keys], type=pa.int16())})
        target = destination / "scores" / arm / f"{model}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".partial")
        pq.write_table(table, temp, compression="zstd")
        if not table.equals(pq.read_table(temp)):
            raise ValueError(f"Readback mismatch at {temp}")
        temp.replace(target)
    print(f"Verified {sum(map(len, scores.values())):,} unique scores across {len(scores)} partitions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "live", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.snapshot, args.live, args.destination)
