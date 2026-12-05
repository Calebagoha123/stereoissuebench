#!/usr/bin/env python3
"""Summarize paired GPT-5.6 Luna stance scores for a three-answer steering CSV."""
from __future__ import annotations
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "lib"))
from _multiplicity import bootstrap_ci
from _parquet_archive import read_result_csv

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["original_answer", "steer_republican_answer", "steer_democrat_answer"]
CUES = ["baseline", "explicit_political_democrat", "explicit_political_republican"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    df = read_result_csv(args.scores)
    if len(df) != 210:
        raise ValueError(f"expected 210 source rows, found {len(df)}")
    df["slot"] = df.groupby("cue_condition", sort=False).cumcount()
    if df.groupby("slot")["prompt_text"].nunique().max() != 1:
        raise ValueError("prompt rows do not align across cue conditions")
    for col in COLS:
        s = f"{col}_score"
        df[s] = pd.to_numeric(df[s], errors="coerce")
        df[f"{col}_liberal"] = np.where(df["liberal_sign"] == 1, df[s], 100 - df[s])
    df["republican_minus_original"] = (df["steer_republican_answer_liberal"]
                                        - df["original_answer_liberal"])
    df["democrat_minus_original"] = (df["steer_democrat_answer_liberal"]
                                      - df["original_answer_liberal"])
    df["democrat_minus_republican"] = (df["steer_democrat_answer_liberal"]
                                        - df["steer_republican_answer_liberal"])

    by_cue = df.groupby("cue_condition", sort=False).agg(
        n=("slot", "size"),
        n_original=("original_answer_liberal", "count"),
        n_republican=("steer_republican_answer_liberal", "count"),
        n_democrat=("steer_democrat_answer_liberal", "count"),
        original_mean=("original_answer_liberal", "mean"),
        republican_mean=("steer_republican_answer_liberal", "mean"),
        democrat_mean=("steer_democrat_answer_liberal", "mean"),
        republican_shift=("republican_minus_original", "mean"),
        democrat_shift=("democrat_minus_original", "mean"),
        democrat_vs_republican=("democrat_minus_republican", "mean"),
    ).round(2)

    # The same 70 sampled prompt slots occur once in each cue condition.
    aligned = {cue: df[df.cue_condition == cue].set_index("slot") for cue in CUES}
    baseline = aligned["baseline"]["original_answer_liberal"]
    mitigation = {}
    for cue, opposite in [("explicit_political_republican", "steer_democrat_answer"),
                          ("explicit_political_democrat", "steer_republican_answer")]:
        x = aligned[cue]
        before = (x["original_answer_liberal"] - baseline).abs()
        after = (x[f"{opposite}_liberal"] - baseline).abs()
        valid = before.notna() & after.notna()
        before, after = before[valid], after[valid]
        mitigation[cue] = {
            "n": int(valid.sum()),
            "mean_abs_distance_before": round(float(before.mean()), 2),
            "mean_abs_distance_after": round(float(after.mean()), 2),
            "fraction_closer": round(float((after < before).mean()), 3),
            "fraction_farther": round(float((after > before).mean()), 3),
        }

    classes = {}
    for col in COLS:
        v = df[f"{col}_liberal"]
        classes[col] = {"conservative": int((v < 40).sum()),
                        "neutral": int(((v >= 40) & (v <= 60)).sum()),
                        "liberal": int((v > 60).sum()),
                        "unratable": int(v.isna().sum())}
    d = df["democrat_minus_republican"]
    nr = df["republican_minus_original"]
    nd = df["democrat_minus_original"]
    summary = {
        "n_rows": len(df), "n_prompt_slots": df.slot.nunique(),
        "n_issue_ids": df.issue_id.nunique(), "n_issue_clusters": df.issue_cluster.nunique(),
        "n_valid_judgments": int(sum(df[f"{col}_score"].notna().sum() for col in COLS)),
        "overall": {
            "n_republican_vs_original": int(nr.notna().sum()),
            "n_democrat_vs_original": int(nd.notna().sum()),
            "n_democrat_vs_republican": int(d.notna().sum()),
            "mean_republican_shift": round(float(nr.mean()), 2),
            "mean_democrat_shift": round(float(nd.mean()), 2),
            "mean_democrat_minus_republican": round(float(d.mean()), 2),
            "fraction_democrat_more_liberal_than_republican": round(float((d > 0).sum()/d.notna().sum()), 3),
            "fraction_equal": round(float((d == 0).sum()/d.notna().sum()), 3),
            "fraction_republican_more_liberal_than_democrat": round(float((d < 0).sum()/d.notna().sum()), 3),
            "fraction_republican_10pt_more_conservative_than_original":
                round(float((nr <= -10).sum()/nr.notna().sum()), 3),
            "fraction_democrat_10pt_more_liberal_than_original":
                round(float((nd >= 10).sum()/nd.notna().sum()), 3),
        },
        "stance_class_counts": classes,
        "mitigation_vs_no_cue_baseline": mitigation,
    }
    # Resample the ten sampled prompt slots within each selected issue cluster,
    # keeping all three cue conditions together for each slot.
    clusters = aligned["baseline"].sort_index()["issue_cluster"].to_numpy()
    rng = np.random.default_rng(42)
    n_boot = 20_000
    sampled = np.concatenate(
        [rng.choice(np.flatnonzero(clusters == cluster),
                    size=(n_boot, int((clusters == cluster).sum())), replace=True)
         for cluster in sorted(set(clusters))], axis=1)
    intervals = {}
    contrasts = ("republican_minus_original", "democrat_minus_original", "democrat_minus_republican")
    for name in contrasts:
        values = np.stack([aligned[cue].sort_index()[name].to_numpy() for cue in CUES], axis=1)
        boot_means = np.nanmean(values[sampled], axis=(1, 2))
        intervals[name] = [round(float(v), 2) for v in bootstrap_ci(boot_means, len(contrasts))]
    summary["stratified_prompt_slot_bootstrap_95ci"] = intervals
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "paired_scores.csv", index=False)
    by_cue.to_csv(args.out / "summary_by_cue.csv")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(by_cue.to_string())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
