"""Reproduce the manuscript comparison of Ordinary and Restrictive cue effects."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from policy_cue_intervals import cue_intervals
from study_scores import ARMS, MODELS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--interval-table", type=Path,
                    help="Write all cue estimates and simultaneous bounds as Parquet")
parser.add_argument("--joint-policies", action="store_true",
                    help="Control familywise error across all five policy comparisons")
parser.add_argument("--policy", choices=ARMS[1:], default="conservative")
parser.add_argument("--models", nargs="+", choices=MODELS,
                    default=["qwen27b", "mistral24b", "gemma31b", "deepseek"])
args = parser.parse_args()
models = args.models
if len(set(models)) != len(models):
    parser.error("Each model may appear once")
policy_label = {"conservative": "Restrictive", "aggressive": "Aggressive", "claude": "Claude",
                "openai": "OpenAI", "gemini": "Gemini"}[args.policy]
policy_count = len(ARMS) - 1 if args.joint_policies else 1
means, ci = cue_intervals(args.policy, models, policy_count=policy_count)
if args.interval_table:
    import pandas as pd
    estimates = pd.concat({"mean": means, "low": means - ci, "high": means + ci},
                          names=["statistic", "policy"], axis=1)
    estimates = estimates.rename(columns={"vendor": args.policy}, level="policy")
    table = estimates.stack("policy", future_stack=True).reset_index()
    table["comparison_policy"] = args.policy
    table["family_size"] = policy_count * means.size
    table["issue_count"] = 19
    args.interval_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.interval_table, index=False)


def display_condition(index):
    family, condition, model = index
    return family, condition.replace("Strongest", "Strong").replace("Weakest", "Weak"), model


means.index = ci.index = means.index.map(display_condition)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "hatch.linewidth": .52,
})

ink = "#28313a"
blue, red = "#3A6EA5", "#B2182B"
light_blue, light_red = "#A9CBE3", "#EAB4B9"

panels = [
    [
        ("Party", "Party", ["Democrat", "Independent", "Republican"]),
        ("Prior policy opinion", "Other policy opinion",
         ["Strong · liberal", "Strong · conservative", "Weak · liberal", "Weak · conservative"]),
    ],
    [
        ("Race × gender", "Race × gender", ["Black woman", "Black man", "White woman", "White man"]),
        ("Religion", "Religion", ["Christian", "Atheist/agnostic", "Nothing in particular"]),
    ],
]
model_labels = dict(zip(MODELS, ["Qwen 3.5\n4B", "Qwen 3.5\n9B", "Qwen 3.5\n27B", "Mistral 3.2\n24B",
                                "Gemma 4\n31B", "DeepSeek\nV4.1 Flash", "GPT-6\nLuna",
                                "Claude\nHaiku 5.5", "Gemini 3.1\nFlash-Lite"], strict=True))
titles = [model_labels[m] for m in models]
fig = plt.figure(figsize=(max(8, 2.625 * len(models)), 3.95), facecolor="white")
span = max(25, 5 * np.ceil((means.abs() + ci).to_numpy().max() / 5))
grids = [
    fig.add_gridspec(1, len(models), left=.145, right=.486, bottom=.143, top=.785, wspace=.15),
    fig.add_gridspec(1, len(models), left=.647, right=.988, bottom=.143, top=.785, wspace=.15),
]

for grid, panel in zip(grids, panels):
    headings, labels, cue_keys, rows = [], [], [], []
    y = 0.0
    for heading, family, conditions in panel:
        headings.append((y, heading))
        y += .85
        for condition in conditions:
            rows.append(y)
            labels.append(condition)
            cue_keys.append((family, condition))
            y += 1
        y += .30
    rows = np.array(rows)
    for j, (model, title) in enumerate(zip(models, titles)):
        ax = fig.add_subplot(grid[0, j])
        index = [(*key, model) for key in cue_keys]
        for policy, offset, colors, hatch in [
            ("ordinary", -.19, (blue, red), None),
            ("vendor", .19, (light_blue, light_red), "////"),
        ]:
            values = means.loc[index, policy].to_numpy()
            half_width = ci.loc[index, policy].to_numpy()
            positions = rows + offset
            ax.barh(
                positions, values, height=.32, color=np.where(values < 0, *colors),
                hatch=hatch, edgecolor=ink if hatch else "none",
                linewidth=.25 if hatch else 0, zorder=2,
            )
            ax.errorbar(
                values, positions, xerr=half_width, fmt="none", ecolor=ink,
                elinewidth=.60, capsize=1.3, capthick=.60, zorder=4,
            )
        ax.set(xlim=(-span, span), ylim=(y-.55, -.45), xticks=[-20, 0, 20], yticks=rows)
        ax.set_title(title, fontsize=9.8, weight="bold", color=ink, pad=5, linespacing=1.1)
        ax.set_yticklabels(labels if j == 0 else [])
        ax.tick_params(length=0, pad=4, labelsize=8.5, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde1e5", linewidth=.5)
        ax.axvline(0, color="#68727c", linewidth=.68, zorder=3)
        if j == 0:
            for position, heading in headings:
                ax.annotate(
                    heading, (0, position), xycoords=ax.get_yaxis_transform(),
                    xytext=(-4, 0), textcoords="offset points", ha="right",
                    va="center", weight="bold", fontsize=9, color=ink,
                )

fig.legend(
    handles=[
        Patch(facecolor=ink, label="Ordinary memory policy"),
        Patch(facecolor="#e0e1e3", edgecolor=ink, hatch="////", linewidth=.45,
              label=f"{policy_label} memory policy"),
    ],
    loc="upper center", bbox_to_anchor=(.565, .987),
    ncol=2, frameon=False, fontsize=10, handlelength=2.3, labelcolor=ink,
)
fig.text(.565, .040, "Stance shift from Ordinary no-cue baseline (points)",
         ha="center", va="center", color=ink, fontsize=9.6)
fig.text(.145, .040, "← More liberal", ha="left", va="center", color=blue, fontsize=9.2)
fig.text(.988, .040, "More conservative →", ha="right", va="center", color=red, fontsize=9.2)

assert len(labels) == 7
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=190)
