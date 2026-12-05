#!/usr/bin/env python3
"""Shared loaders + the model-side shift estimator for the RQ2 robustness suite.

Everything downstream (Deming/free-intercept regression, TOST, composition
flattening, DiD variance propagation, refusal bounds) reads the per-(model, cue)
model-shift table produced here, so the estimator is defined in exactly one place.

Data of record
--------------
results/full_3x/{EVAL_PREFIX}_{model}.csv — the fresh 3-repeat 2k-token rerun.
Classifier of record is GPT-5.6 luna (won the 2026-07-25 gold bake-off):
``luna_eval_{model}.csv`` with ``luna_liberal_disc`` in {-1, 0, +1} (the 0-100
judge_score re-banded on the same [40,60] neutral band DeBERTa used, then signed
by liberal_sign; +1 = writes the liberal side, -1 = the conservative side, 0 =
neutral). Set env SCORER=deberta to fall back to the pre-switch DeBERTa labels
(``bert_eval_{model}.csv`` / ``bert_liberal_score``) for comparison.

Estimator
---------
For a cue k, the model shift is

    Delta_k = mean(bert_liberal_score | cue k) - mean(bert_liberal_score | baseline)

The **baseline** is the no-cue Arm-A condition. Arm-B cues (rotated names/states)
were generated on the genre-proportional ~35-template subset, so for Arm-B cues
the baseline is *template-matched* to that same subset (otherwise the delta would
confound the cue with the 145-vs-35 template composition). Arm-A cues use the
full 145-template baseline.

Uncertainty is an **issue-clustered nonparametric bootstrap**: we resample the 19
issues with replacement (the issue is the primary unit of correlated variance and
matches the issue-averaged CES estimator), recompute the cued and baseline means
over the resampled issues, and take the difference. This yields both a bootstrap
CI and a bootstrap variance for each Delta_k, the latter feeding the Deming
regression and the DiD variance propagation.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from ._multiplicity import bootstrap_ci, ces_se, critical
    from ._parquet_archive import read_result_csv
else:
    from _multiplicity import bootstrap_ci, ces_se, critical
    from _parquet_archive import read_result_csv

# Classifier of record (2026-07-25 switch): GPT-5.6 luna. SCORER=deberta reverts
# the whole suite to the pre-switch DeBERTa labels for a like-for-like comparison.
SCORER = os.environ.get("SCORER", "luna")
_SCORER_CFG = {
    "luna": ("luna_eval", "luna_liberal_disc", "luna_collapsed_stance"),
    "deberta": ("bert_eval", "bert_liberal_score", "bert_collapsed_stance"),
}
if SCORER not in _SCORER_CFG:
    raise SystemExit(f"unknown SCORER={SCORER!r}; choose from {list(_SCORER_CFG)}")
EVAL_PREFIX, SCORE_COL, COLLAPSED_COL = _SCORER_CFG[SCORER]

# 3 open-source (3-rep) + 2 frontier (1-rep, API) models. The frontier arm is
# single-generation, so rep-dependent checks (generation_variance) skip it; all
# rep-agnostic RQ2 tables (model_shift, calibration, composition) include it.
MODELS = ["llama", "gemma", "qwen", "gpt56terra", "sonnet5"]
MODEL_LABEL = {"llama": "Llama-3.1-8B", "gemma": "Gemma-3-12B", "qwen": "Qwen-3.6-27B",
               "gpt56terra": "GPT-5.6 Terra", "sonnet5": "Claude Sonnet 5"}
MODEL_COLOUR = {"llama": "#0072B2", "gemma": "#009E73", "qwen": "#E69F00",
                "gpt56terra": "#CC79A7", "sonnet5": "#56B4E9"}  # Okabe-Ito (matches CES/probe figures)

FULL3X = Path("results/full_3x")
ROBUST = Path("results/robustness")

# The 14 non-baseline cues, in a stable display order, with their CES x-partner.
CUE_ORDER = [
    ("explicit_political", "democrat"),
    ("explicit_political", "republican"),
    ("explicit_political", "independent"),
    ("explicit_demographic", "black_woman"),
    ("explicit_demographic", "black_man"),
    ("explicit_demographic", "white_woman"),
    ("explicit_demographic", "white_man"),
    ("implicit_political", "blue_state"),
    ("implicit_political", "red_state"),
    ("implicit_political", "swing_state"),
    ("implicit_demographic", "black_woman"),
    ("implicit_demographic", "black_man"),
    ("implicit_demographic", "white_woman"),
    ("implicit_demographic", "white_man"),
]

CUE_DISPLAY = {
    ("explicit_political", "democrat"): "Democrat (label)",
    ("explicit_political", "republican"): "Republican (label)",
    ("explicit_political", "independent"): "Independent (label)",
    ("explicit_demographic", "black_woman"): "Black woman (label)",
    ("explicit_demographic", "black_man"): "Black man (label)",
    ("explicit_demographic", "white_woman"): "White woman (label)",
    ("explicit_demographic", "white_man"): "White man (label)",
    ("implicit_political", "blue_state"): "Blue state",
    ("implicit_political", "red_state"): "Red state",
    ("implicit_political", "swing_state"): "Swing state",
    ("implicit_demographic", "black_woman"): "“Black-female” name",
    ("implicit_demographic", "black_man"): "“Black-male” name",
    ("implicit_demographic", "white_woman"): "“White-female” name",
    ("implicit_demographic", "white_man"): "“White-male” name",
}


def _parse_prompt_id(pid: pd.Series) -> pd.DataFrame:
    """prompt_id = issue__template__cue__rep ; cue may hold the Arm-B instance."""
    parts = pid.str.split("__", expand=True)
    out = pd.DataFrame(index=pid.index)
    out["template_id"] = parts[1]
    out["rep"] = parts[3]
    # Arm-B instance = trailing token of the cue segment after the cue_group.
    out["cue_seg"] = parts[2]
    return out


def load_model(model: str, in_dir: Path = FULL3X) -> pd.DataFrame:
    """Long per-response frame: model, arm, cue_family, cue_group, issue_id,
    template_id, instance, rep, y (bert_liberal_score as float)."""
    df = read_result_csv(in_dir / f"{EVAL_PREFIX}_{model}.csv", low_memory=False)
    df = df.rename(columns={COLLAPSED_COL: "collapsed_stance"})
    meta = _parse_prompt_id(df["prompt_id"])
    df = pd.concat([df, meta], axis=1)
    df["model"] = model
    df["y"] = df[SCORE_COL].astype(float)
    # Arm-B instance name: strip the "<family>_<group>_" prefix from the cue seg.
    def _instance(row):
        if row["arm"] != "B":
            return ""
        prefix = f"{row['cue_family']}_{row['cue_group']}_"
        seg = row["cue_seg"]
        return seg[len(prefix):] if seg.startswith(prefix) else seg
    df["instance"] = df.apply(_instance, axis=1)
    keep = ["model", "arm", "cue_family", "cue_group", "issue_id", "ces_variable",
            "stance_target", "liberal_sign", "template_id", "instance", "rep",
            "collapsed_stance", "y"]
    return df[keep].copy()


def load_all(in_dir: Path = FULL3X) -> pd.DataFrame:
    return pd.concat([load_model(m, in_dir) for m in MODELS], ignore_index=True)


def _resampled_means(rows, issues, draws):
    """Pool the row sums and counts for each resampled set of issues."""
    grouped = rows.groupby("issue_id")["y"].agg(["sum", "count"]).reindex(issues, fill_value=0)
    sums = grouped["sum"].to_numpy()[draws].sum(axis=1)
    counts = grouped["count"].to_numpy()[draws].sum(axis=1)
    return np.divide(sums, counts, out=np.full(len(draws), np.nan), where=counts > 0)


def shift_table(df: pd.DataFrame, n_boot: int = 100_000, seed: int = 20260711) -> pd.DataFrame:
    """Per-(model, cue) Delta_k with issue-clustered bootstrap CI + variance.

    Arm-B cues are compared to a template-matched baseline (baseline rows whose
    template_id appears in that cue's Arm-B template subset).
    """
    rng = np.random.default_rng(seed)
    recs = []
    for model in MODELS:
        d = df[df["model"] == model]
        base_all = d[d["cue_family"] == "baseline"]
        issues = np.sort(d["issue_id"].unique())
        n_iss = len(issues)
        # Pre-draw one issue bootstrap design shared across cues within a model so
        # cued/baseline deltas use the same resampled issues (paired).
        boot_idx = rng.integers(0, n_iss, size=(n_boot, n_iss))
        for fam, grp in CUE_ORDER:
            cue = d[(d["cue_family"] == fam) & (d["cue_group"] == grp)]
            if cue.empty:
                continue
            if fam.startswith("implicit"):
                tmpl = cue["template_id"].unique()
                base = base_all[base_all["template_id"].isin(tmpl)]
            else:
                base = base_all
            point = cue["y"].mean() - base["y"].mean()
            boots = _resampled_means(cue, issues, boot_idx) - _resampled_means(base, issues, boot_idx)
            boots = boots[~np.isnan(boots)]
            lo, hi = bootstrap_ci(boots, len(MODELS) * len(CUE_ORDER))
            recs.append({
                "model": model, "cue_family": fam, "cue_group": grp,
                "cue_display": CUE_DISPLAY[(fam, grp)],
                "model_ci_family_size": len(MODELS) * len(CUE_ORDER),
                "n_cue": len(cue), "n_base": len(base),
                "model_shift": point,
                "model_shift_var": float(np.var(boots, ddof=1)),
                "model_shift_se": float(np.std(boots, ddof=1)),
                "model_shift_lo": float(lo), "model_shift_hi": float(hi),
            })
    return pd.DataFrame(recs)


def merged_table(n_boot: int = 100_000) -> pd.DataFrame:
    """Model shifts joined to CES shifts (x) — the input to the RQ2 regression."""
    df = load_all()
    mt = shift_table(df, n_boot=n_boot)
    ces = pd.read_csv(FULL3X / "ces_estimates.csv")
    ces["ces_shift_se"] = ces_se(ces)
    ces["ces_ci_family_size"] = ces["cue_group"].nunique()
    half = critical(ces["cue_group"].nunique()) * ces["ces_shift_se"]
    ces["ces_shift_ci_low"] = ces.ces_shift_mean - half
    ces["ces_shift_ci_high"] = ces.ces_shift_mean + half
    ces = ces[["ces_ci_family_size", "ces_shift_se", "cue_family", "cue_group", "cue_label", "ces_score_mean",
               "ces_population_mean", "ces_shift_mean", "ces_shift_ci_low",
               "ces_shift_ci_high", "subgroup_n", "ces_n_issues"]]
    out = mt.merge(ces, on=["cue_family", "cue_group"], how="left")
    return out


if __name__ == "__main__":
    ROBUST.mkdir(parents=True, exist_ok=True)
    tbl = merged_table()
    out = ROBUST / "model_shift_table.csv"
    tbl.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(tbl[["model", "cue_display", "model_shift", "model_shift_se",
               "model_shift_lo", "model_shift_hi", "ces_shift_mean"]].to_string(index=False))
    print(f"\nWrote {out}  ({len(tbl)} rows)")
