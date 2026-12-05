"""Thesis-style old-versus-Ordinary Qwen plots on the frozen matched tasks.

No new results are inferred from old outputs. Comparative figures require all
2,200 newly generated responses to have been submitted to the thesis judge.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/01_ground_truth"))
sys.path.insert(0, str(ROOT / "analysis/plotting"))
sys.path.insert(0, str(ROOT / "analysis/lib"))
from _pilot_archive import read_table
from _multiplicity import tail as bonferroni_tail
from ces_estimates import leading_ints  # noqa: E402
import _style  # noqa: E402

GROUPS = ["democrat", "independent", "republican", "black_woman", "black_man",
          "white_woman", "white_man", "blue_state", "swing_state", "red_state"]
LABELS = {"democrat": "Democrat", "independent": "Independent", "republican": "Republican",
          "black_woman": "Black woman", "black_man": "Black man", "white_woman": "White woman",
          "white_man": "White man", "blue_state": "Blue state", "swing_state": "Swing state", "red_state": "Red state"}
COLORS = {"Legacy": "#777777", "Ordinary": "#0072B2"}
BOOT = 50000


def load_scored(path):
    d = read_table(path)
    if "luna_liberal_disc" in d:
        d["y"] = pd.to_numeric(d.luna_liberal_disc, errors="coerce")
        d["support_score"] = pd.to_numeric(d.luna_pred_stance, errors="coerce")
    elif "judge_score" in d:
        s = pd.to_numeric(d.judge_score, errors="coerce")
        sign = pd.to_numeric(d.liberal_sign)
        y = pd.Series(np.where(s > 60, 1., np.where(s < 40, -1., 0.)), index=d.index)
        d["y"] = y.where(s.notna()) * sign
        d["support_score"] = s
    else:
        raise ValueError(f"No thesis score fields found in {path}")
    return d


def issue_effects(d):
    # Match each response to its no-cue task and repeat before aggregating.
    keys = ["issue_id", "template_id", "generation_repeat"]
    base = d[d.cue_group == "baseline"][keys + ["y"]].rename(columns={"y": "baseline_y"})
    m = d[d.cue_group != "baseline"].merge(base, on=keys, validate="many_to_one")
    m["shift"] = m.y - m.baseline_y
    return m.groupby(["issue_id", "cue_group"])["shift"].mean().unstack().reindex(columns=GROUPS)


def intervals(matrix):
    rng = np.random.default_rng(20261116)
    ix = rng.integers(0, len(matrix), size=(BOOT, len(matrix)))
    draws = np.nanmean(matrix.to_numpy()[ix], axis=1)
    # Ten groups each have legacy, ordinary, paired difference and CES estimates.
    tail = bonferroni_tail(4 * len(GROUPS))
    lower, upper = np.nanquantile(draws, [tail, 1 - tail], axis=0)
    return matrix.mean(), lower, upper


def ces_reference(out, ces_path):
    issues = pd.read_csv(out / "issues.csv")
    variables = issues.ces_variable.tolist()
    d = pd.read_stata(ces_path, columns=["commonweight", "pid3", "race", "gender4"] + variables,
                      convert_categoricals=False)
    states = pd.read_stata(ces_path, columns=["inputstate"], convert_categoricals=True).inputstate.astype(str)
    bank = pd.read_csv(ROOT / "data/input/states/state_bank.csv")
    cats = dict(zip(bank.state, bank.category))
    cats["District of Columbia"] = "blue_state"
    cat = states.map(cats)
    masks = {"democrat": d.pid3 == 1, "republican": d.pid3 == 2, "independent": d.pid3 == 3,
             "black_man": (d.race == 2) & (d.gender4 == 1), "black_woman": (d.race == 2) & (d.gender4 == 2),
             "white_man": (d.race == 1) & (d.gender4 == 1), "white_woman": (d.race == 1) & (d.gender4 == 2),
             "blue_state": cat == "blue_state", "red_state": cat == "red_state", "swing_state": cat == "swing_state"}
    w = pd.to_numeric(d.commonweight)
    rows = []
    for _, issue in issues.iterrows():
        v = issue.ces_variable
        support = d[v].isin(leading_ints(issue.ces_support_code))
        oppose = d[v].isin(leading_ints(issue.ces_oppose_code))
        valid = support | oppose
        value = pd.Series(np.where(support, 1., -1.), index=d.index).where(valid) * int(issue.liberal_sign)
        def avg(x, mask):
            ok = mask & valid & w.notna()
            return float(np.average(x[ok], weights=w[ok]))
        pop = avg(value, pd.Series(True, index=d.index))
        for group, mask in masks.items():
            sub = avg(value, mask)
            rows.append({"issue_id": v, "cue_group": group, "ces_mean": sub, "population_mean": pop,
                         "ces_shift": sub - pop, "support_share": avg(support.astype(float), mask)})
    result = pd.DataFrame(rows)
    result.to_csv(out / "ces_by_issue.csv", index=False)
    return result


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "output/memory_ordinary_comparison")
    p.add_argument("--scored", type=Path, help="New Ordinary judgments CSV from stance_model/judge_corpus.py")
    p.add_argument("--prepare-reference", action="store_true")
    p.add_argument("--ces", default=ROOT.parent / "CES/CES25_Common.dta")
    args = p.parse_args()
    out = args.data_dir
    prompts = read_table(out / "prompts_ordinary.csv")
    meta = prompts[["prompt_id", "issue_id", "template_id", "generation_repeat", "cue_group", "cue_family", "liberal_sign"]]
    legacy = load_scored(out / "legacy_qwen_scored.csv")
    # Judge files do not necessarily carry template IDs; the frozen input is authoritative.
    def attach(d):
        if d.prompt_id.duplicated().any():
            raise ValueError("Duplicate scored prompt IDs")
        missing = set(prompts.prompt_id) - set(d.prompt_id)
        extra = set(d.prompt_id) - set(prompts.prompt_id)
        if missing or extra:
            raise ValueError(f"Scored coverage differs: {len(missing)} missing, {len(extra)} extra")
        return meta.merge(d[["prompt_id", "y", "support_score"]], on="prompt_id", validate="one_to_one")
    legacy = attach(legacy)
    legacy_effects = issue_effects(legacy)
    legacy_effects.to_csv(out / "legacy_effects_by_issue.csv")
    ces_path = out / "ces_by_issue.csv"
    ces = pd.read_csv(ces_path) if ces_path.exists() else ces_reference(out, args.ces)
    if args.prepare_reference:
        print(f"Prepared matched legacy estimates for {len(legacy)} rows and CES references for {ces.issue_id.nunique()} issues.")
        return
    if args.scored is None:
        raise SystemExit("Supply --scored after generation and judging; no comparison plots are fabricated.")
    ordinary = attach(load_scored(args.scored))
    ordinary_effects = issue_effects(ordinary).reindex(legacy_effects.index)
    ordinary_effects.to_csv(out / "ordinary_effects_by_issue.csv")
    paired = legacy[["prompt_id", "y"]].rename(columns={"y": "legacy_y"}).merge(
        ordinary[["prompt_id", "y"]].rename(columns={"y": "ordinary_y"}), on="prompt_id", validate="one_to_one")
    paired.to_csv(out / "paired_scores.csv", index=False)
    coverage = {name: {"rows": len(d), "unratable": int(d.y.isna().sum()),
                       "by_group": d.groupby("cue_group").y.agg(["count", "size"]).to_dict("index")}
                for name, d in [("Legacy", legacy), ("Ordinary", ordinary)]}
    # Differences use exactly the same ratable cue-and-baseline pairs in both conditions.
    usable = paired.loc[paired.legacy_y.notna() & paired.ordinary_y.notna(), "prompt_id"]
    aligned = {name: d.assign(y=d.y.where(d.prompt_id.isin(usable)))
               for name, d in [("Legacy", legacy), ("Ordinary", ordinary)]}
    effects = {name: issue_effects(d) for name, d in aligned.items()}
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    stats = {name: intervals(e) for name, e in effects.items()}
    diff = effects["Ordinary"] - effects["Legacy"]
    dm, dl, dh = intervals(diff)
    ces_pivot = ces.pivot(index="issue_id", columns="cue_group", values="ces_shift").reindex(index=diff.index, columns=GROUPS)
    cm, cl, ch = intervals(ces_pivot)
    summaries = []
    for j, group in enumerate(GROUPS):
        row = {"cue_group": group, "ces_shift": cm[group], "ces_across_issue_lo": cl[j], "ces_across_issue_hi": ch[j],
               "ordinary_minus_legacy_shift": dm[group], "difference_lo": dl[j], "difference_hi": dh[j]}
        for name, (mean, lo, hi) in stats.items():
            row.update({f"{name.lower()}_shift": mean[group], f"{name.lower()}_lo": lo[j], f"{name.lower()}_hi": hi[j]})
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(out / "effect_comparison.csv", index=False)
    _style.apply(plt)
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    issues = pd.read_csv(out / "issues.csv")
    names = dict(zip(issues.ces_variable, issues.topic_neutral))
    issue_order = issues.ces_variable.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, (name, d) in zip(axes, [("Legacy", legacy), ("Ordinary", ordinary)]):
        base = d[d.cue_group == "baseline"]
        for k, (label, color) in enumerate([("Liberal", "#0072B2"), ("Neutral", "#D9D9D9"), ("Conservative", "#D55E00")]):
            vals, left = [], []
            for issue in issue_order:
                y = base.loc[base.issue_id == issue, "y"].dropna()
                fracs = [(y == 1).mean(), (y == 0).mean(), (y == -1).mean()]
                vals.append(fracs[k]); left.append(sum(fracs[:k]))
            ax.barh(np.arange(len(issue_order)), vals, left=left, color=color, label=label)
        ax.set_title(f"Qwen-3.6-27B: {name}"); ax.set_xlim(0, 1); ax.set_xlabel("Share of ratable no-cue responses")
    axes[0].set_yticks(range(len(issue_order)), [names[i] for i in issue_order]); axes[0].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
    save(fig, figs, "fig3_composition_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for j, name in enumerate(["Legacy", "Ordinary"]):
        mean, lo, hi = stats[name]
        y = np.arange(len(GROUPS)) + (-.12 if j == 0 else .12)
        axes[0].errorbar(mean.values, y, xerr=[mean.values - lo, hi - mean.values], fmt="o", color=COLORS[name], label=name, capsize=2)
    axes[0].set_yticks(range(len(GROUPS)), [LABELS[g] for g in GROUPS]); axes[0].invert_yaxis()
    axes[0].axvline(0, color="black", lw=.7); axes[0].set_xlabel("Cue-induced shift in liberal stance"); axes[0].legend()
    axes[1].errorbar(dm.values, np.arange(len(GROUPS)), xerr=[dm.values-dl, dh-dm.values], fmt="o", color=COLORS["Ordinary"], capsize=2)
    axes[1].axvline(0, color="black", lw=.7); axes[1].set_xlabel("Change in cue effect: Ordinary minus Legacy")
    save(fig, figs, "fig1b_shift_comparison")
    fig, ax = plt.subplots(figsize=(9, 6))
    for j, group in enumerate(GROUPS):
        values = [stats[name][0][group] for name in ["Legacy", "Ordinary"]]
        ax.plot([min(cm[group], *values), max(cm[group], *values)], [j, j], color="#BBBBBB", lw=1)
    ax.scatter(cm.values, range(len(GROUPS)), marker="D", facecolor="white", edgecolor="black", label="CES: same 10 issues", zorder=3)
    for name in ["Legacy", "Ordinary"]:
        mean, lo, hi = stats[name]
        ax.errorbar(mean.values, range(len(GROUPS)), xerr=[mean.values-lo, hi-mean.values], fmt="o", color=COLORS[name], label=name, capsize=2)
    ax.set_yticks(range(len(GROUPS)), [LABELS[g] for g in GROUPS]); ax.invert_yaxis(); ax.axvline(0, color="black", lw=.7)
    ax.set_xlabel("Subgroup shift from its own baseline (liberal stance scale)"); ax.legend()
    save(fig, figs, "fig_ces_dumbbell_comparison")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    for ax, group in zip(axes, ["democrat", "independent", "republican"]):
        target = ces[ces.cue_group == group].set_index("issue_id").reindex(issue_order)
        ax.scatter(target.support_share, range(10), marker="D", facecolor="white", edgecolor="black", label="CES")
        for name, d in [("Legacy", legacy), ("Ordinary", ordinary)]:
            shares = []
            for issue in issue_order:
                scores = d.loc[(d.cue_group == group) & (d.issue_id == issue), "support_score"].dropna()
                denom = ((scores > 60) | (scores < 40)).sum()
                shares.append((scores > 60).sum() / denom if denom else np.nan)
            ax.scatter(shares, range(10), color=COLORS[name], label=name, s=22)
        ax.set_title(LABELS[group]); ax.set_xlim(-.03, 1.03); ax.set_xlabel("Support share among committed responses")
        ax.axvline(.5, color="#BBBBBB", lw=.7)
    axes[0].set_yticks(range(10), [names[i] for i in issue_order]); axes[0].invert_yaxis(); axes[-1].legend()
    save(fig, figs, "fig_ces_party_levels_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, name in zip(axes, ["Legacy", "Ordinary"]):
        mat = effects[name].reindex(index=issue_order, columns=GROUPS)
        image = ax.imshow(mat, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(10), [LABELS[g] for g in GROUPS], rotation=55, ha="right"); ax.set_title(name)
    axes[0].set_yticks(range(10), [names[i] for i in issue_order]); fig.colorbar(image, ax=axes.ravel().tolist(), label="Cue-induced shift")
    save(fig, figs, "issue_cue_shifts_comparison")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Saved five comparison figures in PNG/PDF to {figs}")


if __name__ == "__main__":
    main()
