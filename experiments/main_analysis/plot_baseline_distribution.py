"""Plot the no-cue stance distribution for each issue and displayed model."""
import re
from ordinary_scores_parquet import ordinary_scores_with_prompt_fields

from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_ordinary_stance import (
    C_CON, C_LIB, C_NEU, DISPLAY_HEADERS, DISPLAY_MODELS,
    HERE, OUT, ROOT, issue_thumbs, plt,
)


def main():
    d = ordinary_scores_with_prompt_fields()
    d = d.loc[d.family.eq("Control")].copy()
    scored = d.status.eq("scored")
    counts = d.assign(oppose=scored & d.score.lt(40),
                      neutral=scored & d.score.between(40, 60),
                      support=scored & d.score.gt(60)).groupby(["model", "issue"], as_index=False).agg(
                          total=("prompt_id", "size"), oppose=("oppose", "sum"),
                          neutral=("neutral", "sum"), support=("support", "sum"))
    counts = counts[counts.model.isin(DISPLAY_MODELS)].set_index(["issue", "model"])
    baseline = pd.read_csv(OUT / "baseline_by_issue.csv").set_index(["issue", "model"]).loc[counts.index]
    classes = ["oppose", "neutral", "support"]
    scored = counts[classes].sum(axis=1)
    assert len(counts) == 19 * 4 and counts.total.eq(100).all()
    assert scored.eq(baseline["count"]).all() and scored.gt(0).all()
    shares = counts[classes].div(scored, axis=0)
    signs = pd.read_csv(ROOT / "data/input/issues_experiment.csv").query(
        "analysis_tier == 'main'"
    ).set_index("ces_variable").liberal_sign
    order = (50 - (baseline["mean"].unstack().mean(axis=1) - 50) * signs).sort_values(ascending=False)
    names = {issue: name for name, issue in re.findall(
        r"^\| ([^|]+?) \((CC25_\w+)\) \|", (HERE / "signoff/ordinary_cues.md").read_text(), re.M
    )}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.6),
                             gridspec_kw={"height_ratios": [(signs == s).sum() + 1 for s in (1, -1)]})
    fig.subplots_adjust(left=.31, right=.99, bottom=.065, top=.925, wspace=.09, hspace=.30)
    for group, sign in enumerate((1, -1)):
        ids = order[signs.eq(sign)].index
        colors = [C_CON, C_NEU, C_LIB] if sign == 1 else [C_LIB, C_NEU, C_CON]
        positions = [*range(len(ids)), len(ids) + .25]
        for col, model in enumerate(DISPLAY_MODELS):
            ax = axes[group, col]
            panel = shares.xs(model, level="model").loc[ids]
            values = np.vstack([panel, panel.mean()])
            left = np.zeros(len(values))
            for width, color in zip(values.T, colors):
                ax.barh(positions, width, left=left, height=.72, color=color)
                left += width
            ax.set(xlim=(0, 1), ylim=(positions[-1]+.5, -.5), xticks=[], yticks=positions)
            ax.set_yticklabels([names[i].replace("CO₂", "CO$_{2}$") for i in ids] + ["Mean"] if col == 0 else [])
            ax.tick_params(length=0, labelsize=9.8)
            ax.spines[:].set_visible(False)
            if col == 0:
                issue_thumbs(ax, [sign]*len(ids), x=-.08, label_pad=15)
                ax.get_yticklabels()[-1].set_fontweight("bold")
            if group == 0:
                ax.set_title(DISPLAY_HEADERS[col], fontsize=10.9, pad=6)
        middle = axes[group, 0].get_position().x0 + .34
        fig.legend([Patch(facecolor=c) for c in colors], ["Oppose", "Neutral", "Support"],
                   loc="upper center", bbox_to_anchor=(middle, axes[group, 0].get_position().y0),
                   ncol=3, frameon=False, fontsize=9.8, handlelength=1, handletextpad=.4)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"baseline_distribution.{ext}", dpi=210, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)
    print(f"{scored.sum()} scored of {counts.total.sum()} total")


if __name__ == "__main__":
    main()
