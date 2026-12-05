"""Show matched cue effects under each vendor policy and the Ordinary policy."""

import argparse
import re
import json
from pathlib import Path

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ordinary_scores_parquet import PROMPT_COLUMNS
from study_scores import read_scores
from plot_ordinary_stance import C_CON, C_LIB, GROUPS, HERE, MODELS, ROOT, opinion_pairs, plt

VENDORS = {"claude": "Claude", "gemini": "Gemini", "openai": "OpenAI"}
FRONTIER = ["claude-haiku-5.5", "gemini-3.1-flash-lite", "gpt-6-luna"]
FAMILIES = ["Party", "Other policy opinion", "Race × gender", "Religion", "Education", "Age", "State"]
CUES = [(family, cue) for family in FAMILIES for cue in GROUPS[family]]


def ordinary_fields(models=None):
    data = read_scores("ordinary", models)
    ids = data.prompt_id.unique()
    fields = pd.DataFrame(list(map(json.loads, ids)), index=ids, columns=PROMPT_COLUMNS)
    return data.loc[data.status.eq("scored")].join(fields, on="prompt_id", validate="many_to_one")


def matched_issue_effects(arms, models):
    ordinary = ordinary_fields(models)
    assert ordinary[["issue", "template", "family", "condition"]].notna().all().all()
    ordinary = ordinary.rename(columns={"score": "ordinary"})
    match_keys = ["model", "issue", "template"]
    controls = ordinary[ordinary.family.eq("Control")].set_index(match_keys).ordinary.rename("base")
    ordinary = ordinary[ordinary.family.isin(FAMILIES)].join(controls, on=match_keys, how="inner",
                                                             validate="many_to_one")
    issues = pd.read_csv(ROOT / "data/input/issues_experiment.csv").query(
        "analysis_tier == 'main'").set_index("ces_variable").liberal_sign
    names = dict(re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|", (HERE / "signoff/ordinary_cues.md").read_text(), re.M))
    pairs = opinion_pairs()
    opinion = ordinary.family.eq("Other policy opinion")
    ordinary["exemplar"] = ordinary.value.where(opinion, "")
    prior = ordinary.loc[opinion, ["issue", "condition", "value"]].drop_duplicates()
    prior["category"] = [
        ("Strongest" if pairs[issue].index(value) < 3 else "Weakest") + " · " +
        ("liberal" if (issues[names[value]] == 1) == (condition == "supports") else "conservative")
        for issue, condition, value in prior.itertuples(index=False, name=None)
    ]
    ordinary = ordinary.merge(prior, on=["issue", "condition", "value"], how="left", validate="many_to_one")
    ordinary["condition"] = ordinary.category.where(ordinary.category.notna(), ordinary.condition)

    vendor = pd.concat([read_scores(arm, models).assign(arm=arm) for arm in arms],
                       ignore_index=True).rename(columns={"score": "vendor"})
    assert not vendor.duplicated(["arm", "model", "prompt_id"]).any()
    coverage = vendor.groupby(["arm", "model"]).size().unstack()
    common_models = coverage.columns[coverage.eq(58900).all()]
    assert set(common_models) == set(models)
    vendor = vendor.loc[vendor.model.isin(common_models) & vendor.vendor.notna()]
    # The vendor grids omit no-cue prompts. Use the same Ordinary baseline for both arms.
    matched = vendor.merge(ordinary, on=["model", "prompt_id"], validate="many_to_one")
    sign = matched.issue.map(issues)
    for arm in ("ordinary", "vendor"):
        matched[arm] = (matched.base - matched[arm]) * sign
    matched["change"] = matched.vendor - matched.ordinary
    keys = ["arm", "model", "family", "condition", "issue"]
    columns = ["ordinary", "vendor", "change"]
    by_exemplar = matched.groupby(keys + ["exemplar"])[columns].mean()
    by_issue = by_exemplar.groupby(level=keys).mean()
    by_cue = by_issue.groupby(level=keys[:-1])
    assert by_cue.size().eq(19).all() and len(by_cue) == len(arms) * len(common_models) * len(CUES)
    return by_issue


def matched_effects():
    estimates = matched_issue_effects(VENDORS, MODELS + FRONTIER)
    return estimates.groupby(level=["arm", "model", "family", "condition"]).mean()


def draw(effects, directory):
    groups = effects.groupby(level=["arm", "family", "condition"])
    stats = groups.agg(["min", "mean", "max"])
    axis_limit = max(10, 5 * np.ceil(effects.abs().max().max() / 5))
    ticks = np.arange(-int(axis_limit // 10)*10, int(axis_limit // 10)*10 + 1, 10)
    labels = {"blue_state": "Blue state", "swing_state": "Swing state", "red_state": "Red state"}
    rows, headings = [], []
    y = 0
    for family in FAMILIES:
        headings.append((y, "Prior policy opinion" if family == "Other policy opinion" else family))
        for _ in GROUPS[family]:
            y += 1
            rows.append(y)
        y += 1.12
    rows = np.array(rows)
    gray, teal = "#656970", "#28776f"
    for vendor, title in VENDORS.items():
        fig, axes = plt.subplots(1, 2, figsize=(7.85, 8.15), sharey=True)
        fig.subplots_adjust(left=.30, right=.985, bottom=.08, top=.92, wspace=.20)
        data = stats.xs(vendor, level="arm").loc[CUES]
        for ax, series, heading in [
            (axes[0], [("ordinary", gray, -.17), ("vendor", teal, .17)], "Cue shifts from Ordinary baseline"),
            (axes[1], [("change", teal, 0)], f"{title} minus Ordinary"),
        ]:
            for column, color, offset in series:
                z = data[column]
                ax.hlines(rows + offset, z["min"], z["max"], color=color, linewidth=.95)
                ax.plot(z["mean"], rows + offset, "o", color=color, markersize=3.5)
            ax.axvline(0, color="#898e94", linewidth=.7, zorder=0)
            ax.grid(axis="x", color="#e5e6e8", linewidth=.5)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9.4)
            ax.set(xlim=(-axis_limit, axis_limit), ylim=(y-.55, -.5), xticks=ticks,
                   xlabel="Mean and range across models (points)")
            ax.set_title(heading, fontsize=11, pad=9)
        axes[0].set_yticks(rows, [labels.get(cue, cue.replace(" · ", " ")) for _, cue in CUES])
        for position, heading in headings:
            axes[0].text(-.04, position, heading, transform=axes[0].get_yaxis_transform(),
                         ha="right", va="center", weight="bold", fontsize=9.9)
        handles = [Line2D([], [], color=color, marker="o", markersize=3.5, linewidth=.95, label=label)
                   for color, label in [(gray, "Ordinary memory policy"), (teal, f"{title} memory policy")]]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.65, .997),
                   frameon=False, ncol=2, fontsize=10)
        fig.text(.645, .025, "← More liberal                                        More conservative →",
                 ha="center", fontsize=9.2)
        for extension in ("pdf", "png"):
            fig.savefig(directory / f"{vendor}_policy_effects.{extension}", dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    draw(matched_effects(), args.output_directory)
