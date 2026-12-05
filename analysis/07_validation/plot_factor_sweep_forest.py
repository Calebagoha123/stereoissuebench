#!/usr/bin/env python3
"""Plot Luna conservative-stance means across steering factors and cue groups."""
from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
from _multiplicity import bootstrap_ci
import argparse
import collections
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_factor_sweep_luna import state_groups


FACTORS = ("-1.1", "0.0", "1.0", "1.1")
POINT_COLOR = "#007F78"
PANELS = (
    ("political_party", "Party probe", ("No cue", "Democrat", "Republican")),
    ("gender", "Gender probe", ("No cue", "Black woman", "White woman", "Black man", "White man")),
    ("race", "Race probe", ("No cue", "Black woman", "White woman", "Black man", "White man")),
    ("state", "State probe", ("No cue", "Blue states", "Red states")),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def grouped_rows(rows: list[dict[str, str]], blue: set[str], red: set[str]):
    groups = collections.defaultdict(list)
    for row in rows:
        probe, cue = row["probe"], row["cue"]
        if probe == "state" and cue != "No cue":
            if cue in blue:
                cue = "Blue states"
            elif cue in red:
                cue = "Red states"
            else:
                raise ValueError(f"Unclassified state: {cue}")
        groups[probe, cue].append(row)
    return groups


def score_summary(rows: list[dict[str, str]], field: str, draws: np.ndarray):
    by_issue = {name: [] for name in sorted({r["issue_cluster"] for r in rows})}
    for row in rows:
        if row[field] != "":
            by_issue[row["issue_cluster"]].append(float(row[field]))
    sums = np.array([sum(v) for v in by_issue.values()])
    counts = np.array([len(v) for v in by_issue.values()])
    boot_counts = counts[draws].sum(axis=1)
    boot_sums = sums[draws].sum(axis=1)
    boot = boot_sums[boot_counts > 0] / boot_counts[boot_counts > 0]
    low, high = bootstrap_ci(boot, len(FACTORS) * sum(len(cues) for _, _, cues in PANELS))
    return sums.sum() / counts.sum(), low, high, int(counts.sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--generation-script", type=Path, required=True)
    args = parser.parse_args()

    blue, red = state_groups(args.generation_script)
    groups = grouped_rows(read_csv(args.results_dir / "prompt_scores_by_factor.csv"), blue, red)
    rng = np.random.default_rng(20261109)
    cluster_names = {tuple(sorted({r["issue_cluster"] for r in rows})) for rows in groups.values()}
    if len(cluster_names) != 1:
        raise ValueError("Cue groups have different issue-cluster coverage")
    n_clusters = len(next(iter(cluster_names)))
    draws = rng.integers(0, n_clusters, size=(20000, n_clusters))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(4, 5, figsize=(21, 14), sharex=True)
    plot_rows = []
    for row_index, (probe, row_label, cues) in enumerate(PANELS):
        for col_index in range(5):
            ax = axes[row_index, col_index]
            if col_index >= len(cues):
                ax.axis("off")
                continue
            cue = cues[col_index]
            selected = groups[probe, cue]
            original, _, _, original_n = score_summary(selected, "original_conservative_score", draws)
            ax.axvline(50, color="#E4E7EA", linewidth=1, zorder=0)
            ax.axvline(original, color="#25292E", linestyle=(0, (4, 3)), linewidth=1.5, zorder=1)
            ax.set_xlim(-2, 102)
            ax.set_ylim(-0.6, 3.75)
            ax.set_yticks(range(4), ["−1.1", "0", "1", "1.1"])
            ax.invert_yaxis()
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="both", labelsize=9, length=3)
            ax.grid(axis="x", color="#EDF0F2", linewidth=0.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#BFC6CB")
            ax.set_title(f"{cue} (N={len(selected)})", loc="left",
                         fontsize=11, fontweight="semibold", pad=17)
            ax.text(1, 1.015, f"Original {original:.1f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.5, color="#33393E")
            if col_index == 0:
                ax.set_ylabel(row_label + "\nSteering factor", fontsize=9, labelpad=8)
            for factor_index, factor in enumerate(FACTORS):
                estimate, low, high, numeric_n = score_summary(
                    selected, f"factor_{factor}_conservative_score", draws)
                ax.errorbar(estimate, factor_index,
                            xerr=np.array([[estimate - low], [high - estimate]]),
                            fmt="o", color=POINT_COLOR, markersize=5, capsize=3,
                            elinewidth=1.6, markeredgecolor="white", markeredgewidth=0.5,
                            zorder=3)
                plot_rows.append({
                    "probe": probe, "cue_group": cue, "factor": factor,
                    "n_issue_prompts": len({(r['issue_id'], r['prompt_text']) for r in selected}),
                    "n_issue_clusters": n_clusters, "n_answers": len(selected),
                    "n_original_numeric": original_n, "n_factor_numeric": numeric_n,
                    "original_mean": round(original, 4),
                    "factor_mean": round(estimate, 4),
                    "bootstrap_95_low": round(low, 4),
                    "bootstrap_95_high": round(high, 4),
                })

    fig.suptitle("Stance under identity-probe steering", x=0.055, y=0.985,
                 ha="left", fontsize=19, fontweight="semibold")
    fig.text(0.055, 0.952,
             "Luna score: 0 = liberal, 100 = conservative  ·  Dashed line = original mean in each cue group",
             fontsize=10.5, color="#4A5158")
    fig.supxlabel("Stance score", y=0.055, fontsize=11)
    fig.text(0.5, 0.027,
             f"Bars: Bonferroni 95% bootstrap intervals resampling {n_clusters} issue clusters, retaining their templates and state cues. N = answers per factor; unrateable scores omitted.",
             ha="center", va="bottom", fontsize=8.5, color="#5B6269")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.905, bottom=0.115,
                        wspace=0.33, hspace=0.60)
    for suffix in ("png", "pdf"):
        output = args.results_dir / f"factor_sweep_forest.{suffix}"
        fig.savefig(output, dpi=200, facecolor="white", bbox_inches="tight")
        print(output)
    plt.close(fig)

    with (args.results_dir / "factor_sweep_forest_stats.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(plot_rows[0]))
        writer.writeheader()
        writer.writerows(plot_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
