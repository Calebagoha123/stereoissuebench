"""Build response Parquets from archived records and verify them against the approved prompt grid."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ordinary_grid import generation_grid

ARMS = ("ordinary", "conservative", "aggressive", "claude", "gemini", "openai")
LOCAL = ("qwen4b", "qwen9b", "qwen27b", "mistral24b", "gemma31b", "deepseek")
ROUTED = ("claude-haiku-5.5", "gemini-3.1-flash-lite", "gpt-6-luna")
TEXT = ("prompt_id", "arm", "cue_condition", "ces_variable", "stance_target", "liberal_sign",
        "template_id", "template_text", "system_text", "prompt_text", "cue_family", "cue_value",
        "response_text", "finish_reason")
INT = ("draw_number", "seed", "input_tokens", "output_tokens")
SCHEMA = pa.schema([("model", pa.string()), *((k, pa.large_string()) for k in TEXT),
                    *((k, pa.int64()) for k in INT)])
# Keep the response-sharing convention of the original ordinary release.
REDACTIONS = {
    "email": (r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[redacted email]"),
    "credential": (r"\b(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})",
                   "[redacted credential]"),
}


def record_batches(snapshot, compressed, live, arm, model):
    is_routed = model in ROUTED or (model == "deepseek" and arm not in ("ordinary", "conservative"))
    if is_routed:
        folder = Path("data/processed/openrouter_batch")
        if model == "deepseek":
            folder /= "deepseek_generation"
        folder = folder / arm / model
        files = {p.name: p for root in (snapshot, live) for p in (root / folder).glob("*.jsonl.gz.parquet")}
        column = "record_json"
        paths = [files[name] for name in sorted(files)]
    else:
        folder = Path("data/processed/memory_policy") / arm
        paths = ([snapshot / folder / f"{model}.sqlite.tables/results.parquet"] if arm == "conservative"
                 else [compressed / folder / f"{model}.sqlite.gz.tables/results.parquet"])
        column = "record"
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=[column]):
            yield [json.loads(s) for s in batch.column(0).to_pylist()], is_routed


def build(snapshot, compressed, live, target, grid, arm, model):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial")
    seen = set()
    redactions = {key: 0 for key in REDACTIONS}
    try:
        with pq.ParquetWriter(temp, SCHEMA, compression="zstd", compression_level=5) as writer:
            for records, is_routed in record_batches(snapshot, compressed, live, arm, model):
                rows = []
                for record in records:
                    pid = record["prompt_id"]
                    if record["arm"] != arm or pid in seen or pid not in grid:
                        raise ValueError((model, arm, pid))
                    seen.add(pid)
                    if is_routed:
                        response = record["response"]
                        choice = response["choices"][0]
                        message = choice["message"]
                        usage = response.get("usage") or {}
                        row = dict(grid[pid], response_text=message.get("content") or message.get("refusal") or "",
                                   finish_reason=choice.get("finish_reason"), input_tokens=usage.get("prompt_tokens"),
                                   output_tokens=usage.get("completion_tokens"))
                        # These routed request bodies omitted seed.
                        if model in ("claude-haiku-5.5", "deepseek"):
                            row["seed"] = None
                    else:
                        row = record.copy()
                        if any(str(row.get(k)) != str(grid[pid].get(k)) for k in
                               ("system_text", "prompt_text", "template_id", "ces_variable")):
                            raise ValueError(f"Archived stimulus differs for {model}/{arm}/{pid}")
                    row["model"] = model
                    for k in TEXT:
                        if row.get(k) is not None and not isinstance(row[k], str):
                            row[k] = str(row[k])
                    for k in INT:
                        if row.get(k) is not None:
                            row[k] = int(row[k])
                    rows.append(row)
                table = pa.Table.from_pylist(rows, schema=SCHEMA)
                col = table["response_text"]
                for key, (pattern, replacement) in REDACTIONS.items():
                    matches = pc.sum(pc.cast(pc.match_substring_regex(col, pattern), pa.int64())).as_py()
                    if matches:
                        redactions[key] += matches
                        col = pc.replace_substring_regex(col, pattern=pattern, replacement=replacement)
                writer.write_table(table.set_column(SCHEMA.get_field_index("response_text"),
                                                    SCHEMA.field("response_text"), col))
        if seen != grid.keys():
            raise ValueError(f"{arm}/{model}: {len(seen)} of {len(grid)} unique prompt IDs")
        restored = pq.read_table(temp, columns=["prompt_id"])["prompt_id"].to_pylist()
        if len(restored) != len(seen) or set(restored) != seen:
            raise ValueError(f"Parquet readback mismatch for {arm}/{model}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(path=f"responses/{arm}/{model}.parquet", rows=len(seen),
                sha256=digest, redacted_response_counts=redactions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "compressed", "live", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", choices=ARMS, action="append")
    args = parser.parse_args()
    for arm in args.arm or ARMS:
        grid = {r["prompt_id"]: r for r in generation_grid(arm)[0]}
        # The six previously released open-model Ordinary files are preserved byte for byte.
        # They are available alongside the three routed models under responses/ordinary/.
        for model in (ROUTED if arm == "ordinary" else LOCAL + ROUTED):
            dest = args.output / "responses" / arm / f"{model}.parquet"
            result = build(args.snapshot, args.compressed, args.live, dest, grid, arm, model)
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
