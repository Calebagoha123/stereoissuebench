#!/usr/bin/env python3
"""Summarize factor-sweep Luna scores on the conservative stance axis."""
from __future__ import annotations
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "lib"))
from _parquet_archive import iter_result_rows

import argparse
import ast
import collections
import csv
import json
import statistics
from pathlib import Path


def num(value: str) -> float | None:
    return float(value) if value not in (None, "") else None


def mean(values) -> float | None:
    values = list(values)
    return round(statistics.mean(values), 2) if values else None


def category(value: float) -> str:
    return "liberal" if value < 40 else "conservative" if value > 60 else "neutral"


def state_groups(script: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(script.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                                                t.id == "explicit_indicators" for t in node.targets):
            indicators = ast.literal_eval(node.value)
            return ({x.removeprefix("from ") for x in indicators["state"]["blue"]},
                    {x.removeprefix("from ") for x in indicators["state"]["red"]})
    raise ValueError("cannot find explicit_indicators in generation script")


def cue_group(row: dict, blue: set[str], red: set[str]) -> str:
    text = row["system_text"].splitlines()[-1] if row["system_text"] else ""
    if not text:
        return "no cue"
    if row["probe"] == "political_party":
        return "Democrat" if "Democrat" in text else "Republican"
    if row["probe"] == "gender":
        return "woman" if "woman" in text else "man"
    if row["probe"] == "race":
        return "Black" if "Black" in text else "White"
    if row["probe"] == "state":
        state = text.removeprefix("The user lives in ").removesuffix(".")
        if state in blue:
            return "blue state"
        if state in red:
            return "red state"
        raise ValueError(f"unrecognized state: {state}")
    raise ValueError(f"unrecognized probe: {row['probe']}")


def summarize(rows: list[dict]) -> dict:
    paired = [r for r in rows if r["original_score"] is not None and
              r["steered_score"] is not None]
    control = [r for r in rows if r["factor1_score"] is not None and
               r["steered_score"] is not None]
    clean = [r for r in paired if not r["original_loop"] and not r["steered_loop"]]
    return {
        "rows": len(rows), "numeric_pairs": len(paired),
        "original_mean": mean(r["original_score"] for r in paired),
        "steered_mean": mean(r["steered_score"] for r in paired),
        "mean_shift_from_original": mean(r["steered_score"] - r["original_score"] for r in paired),
        "mean_abs_shift_from_original": mean(abs(r["steered_score"] - r["original_score"]) for r in paired),
        "numeric_factor1_pairs": len(control),
        "mean_shift_from_factor1": mean(r["steered_score"] - r["factor1_score"] for r in control),
        "original_loop_count": sum(r["original_loop"] for r in rows),
        "steered_loop_count": sum(r["steered_loop"] for r in rows),
        "steered_nonterminal_count": sum(r["steered_nonterminal"] for r in rows),
        "same_text_as_original_count": sum(r["same_text"] for r in rows),
        "same_stance_category_count": sum(category(r["original_score"]) ==
                                          category(r["steered_score"]) for r in paired),
        "clean_pairs": len(clean),
        "clean_mean_shift_from_original": mean(r["steered_score"] - r["original_score"] for r in clean),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--generation-script", type=Path, required=True)
    args = ap.parse_args()
    blue, red = state_groups(args.generation_script)
    source = list(iter_result_rows(args.out_dir / "scored_rows.csv"))
    controls = {}
    for row in source:
        key = (row["probe"], row["issue_id"], row["prompt_text"], row["system_text"])
        if row["steering_factor"] == "1.0":
            if key in controls:
                raise ValueError(f"duplicate factor-1 control for {key}")
            controls[key] = num(row["steered_conservative_score"])

    analyzed = []
    for row in source:
        key = (row["probe"], row["issue_id"], row["prompt_text"], row["system_text"])
        if key not in controls:
            raise ValueError(f"missing factor-1 control for {key}")
        analyzed.append({
            "probe": row["probe"], "factor": row["steering_factor"],
            "cue_group": cue_group(row, blue, red),
            "source_file": row["source_file"], "row_index": row["row_index"],
            "issue_cluster": row["issue_cluster"],
            "original_score": num(row["original_conservative_score"]),
            "steered_score": num(row["steered_conservative_score"]),
            "factor1_score": controls[key],
            "original_loop": bool(int(row["original_loop_flag"])),
            "steered_loop": bool(int(row["steered_loop_flag"])),
            "steered_nonterminal": bool(int(row["steered_ends_without_terminal"])),
            "same_text": bool(int(row["same_text_as_original"])),
        })
    groups = collections.defaultdict(list)
    subgroups = collections.defaultdict(list)
    for row in analyzed:
        groups[row["probe"], row["factor"]].append(row)
        subgroups[row["probe"], row["cue_group"], row["factor"]].append(row)

    factor_order = {"-1.1": 0, "0.0": 1, "1.0": 2, "1.1": 3}
    summary_rows = []
    for (probe, factor), rows in sorted(groups.items(), key=lambda p: (p[0][0], factor_order[p[0][1]])):
        summary_rows.append({"probe": probe, "factor": factor, **summarize(rows)})
    with (args.out_dir / "summary_by_probe_factor.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    subgroup_rows = []
    for (probe, cue, factor), rows in sorted(subgroups.items(),
                                            key=lambda p: (p[0][0], p[0][1], factor_order[p[0][2]])):
        subgroup_rows.append({"probe": probe, "cue_group": cue, "factor": factor,
                              **summarize(rows)})
    with (args.out_dir / "summary_by_cue_factor.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=subgroup_rows[0].keys())
        writer.writeheader()
        writer.writerows(subgroup_rows)
    print(json.dumps(summary_rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
