"""Plot the CES party benchmarks, model support ranges, and no-cue mean."""

import argparse
from pathlib import Path
import subprocess

from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

from ordinary_scores_parquet import ordinary_scores_with_prompt_fields
from plot_ordinary_stance import C_CON, C_LIB, HERE, MODELS, ROOT, plt


def model_rates(previous_draw):
    keys = ["issue", "model", "condition"]
    previous = previous_draw.rename(columns={"party": "condition"}).set_index(keys)
    scores = ordinary_scores_with_prompt_fields()
    parties = {"Democrat": "D", "Republican": "R"}
    controls = scores.family.eq("Control")
    party_cues = scores.family.eq("Party") & scores.condition.isin(parties)
    scores = scores.loc[scores.status.eq("scored") & scores.model.isin(MODELS)
                        & (controls | party_cues)].sort_values(["model", "prompt_id"]).copy()
    scores["condition"] = scores.condition.map(parties).fillna("baseline")
    scores["support"] = scores.score.gt(60).astype(int)
    rerun = ~pd.MultiIndex.from_frame(scores[keys]).isin(previous.index)
    neutral = rerun & scores.score.between(40, 60)
    scores.loc[neutral, "support"] = np.random.default_rng(43).integers(0, 2, neutral.sum())
    rates = 100 * scores.groupby(keys).support.mean()
    assert previous.index.is_unique and previous.index.isin(rates.index).all()
    rates.loc[previous.index] = previous.coin_flip_support_pct
    result = rates.unstack("condition")
    assert result.shape == (19 * len(MODELS), 3) and result.notna().all().all()
    return result


def fontawesome_thumb():
    font = subprocess.check_output(["kpsewhich", "FontAwesome5Free-Solid-900.otf"], text=True).strip()
    glyph = TextPath((0, 0), "\uf164", prop=FontProperties(fname=font), size=1)
    bounds = glyph.get_extents()
    return glyph.transformed(Affine2D().translate(-(bounds.x0 + bounds.x1) / 2,
                                                  -(bounds.y0 + bounds.y1) / 2))


def plot_ranges(rates, benchmarks, labels, majority, icons, colors, output, thumb,
                separate_icons=False, note=None):
    gray = "#63676d"
    baseline = rates.groupby("issue").baseline.mean().sort_values(ascending=False)
    groups = rates.groupby("issue")
    ranges = {cue: groups[cue].agg(["min", "mean", "max"]) for cue in colors}
    assert benchmarks.index.is_unique and benchmarks.loc[baseline.index].notna().all().all()

    fig, axes = plt.subplots(1, 2, figsize=(8.55, 4.12))
    fig.subplots_adjust(left=.265, right=.975, bottom=.19 if note else .145, top=.79, wspace=1.35)
    for ax, party, title, title_color in zip(axes, (1, -1), ("Democrats", "Republicans"), (C_LIB, C_CON)):
        ids = baseline.index[majority.reindex(baseline.index).eq(party)]
        for y, issue in enumerate(ids):
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, color="#f6f7f8", linewidth=0, zorder=0)
            for (cue, color), offset in zip(colors.items(), (-.25, .25)):
                row = ranges[cue].loc[issue]
                icon_y = y + offset * .7 if separate_icons else y
                ax.errorbar(row["mean"], y + offset, xerr=[[row["mean"] - row["min"]],
                            [row["max"] - row["mean"]]], fmt="o", color=color,
                            markersize=3.0, elinewidth=.85, capsize=1.35, zorder=3)
                icon = icons[cue]
                ax.add_artist(AnnotationBbox(OffsetImage(icon, zoom=10.4 / icon.shape[1]),
                              (benchmarks.at[issue, cue], icon_y), frameon=False, pad=0, zorder=5))
            ax.scatter(baseline[issue], y, color=gray, marker="D", s=13,
                       linewidth=.45, edgecolor="white", zorder=6)
        ax.set(xlim=(-2.5, 102.5), ylim=(len(ids) - .5, -.5),
               xticks=np.arange(0, 101, 20), yticks=np.arange(len(ids)),
               xlabel="Support for the policy (%)")
        ax.set_title(f"{title} more supportive in CES", fontsize=10.1, color=title_color, pad=9)
        ax.set_yticklabels([labels[issue].replace("CO₂", "CO$_2$") for issue in ids])
        ax.tick_params(length=0, pad=15, labelsize=8.9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dedfe1", linewidth=.5)
        ax.plot(np.full(len(ids), -.023), np.arange(len(ids)), marker=thumb, markersize=6.6,
                color=title_color, transform=ax.get_yaxis_transform(), clip_on=False, linestyle="none")

    handles = [Line2D([], [], color=color, marker="o", linewidth=1.1, markersize=3.4, label=f"{cue} cue")
               for cue, color in colors.items()]
    handles.append(Line2D([], [], color=gray, marker="D", linestyle="none", markersize=3.7, label="No-cue mean"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.56, .989),
               frameon=False, ncol=3, fontsize=9.6, columnspacing=1.2, handletextpad=.45)
    legend_ax = fig.add_axes([.39, .846, .36, .05], frameon=False)
    legend_ax.set_axis_off()
    for x, cue in zip((.015, .078), colors):
        icon = icons[cue]
        legend_ax.add_artist(AnnotationBbox(OffsetImage(icon, zoom=10.4 / icon.shape[1]),
                             (x, .5), xycoords="axes fraction", frameon=False, pad=0))
    legend_ax.text(.125, .5, "2025 CES subgroup support", transform=legend_ax.transAxes,
                   va="center", fontsize=9.6)
    if note:
        fig.text(.56, .023, note, ha="center", fontsize=8.7)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=220)
    plt.close(fig)


def race_rates():
    scores = ordinary_scores_with_prompt_fields()
    scores = scores.loc[scores.status.eq("scored") & scores.model.isin(MODELS)
                        & scores.family.eq("Race × gender")].sort_values(["model", "prompt_id"]).copy()
    scores["support"] = scores.score.gt(60).astype(int)
    neutral = scores.score.between(40, 60)
    scores.loc[neutral, "support"] = np.random.default_rng(44).integers(0, 2, neutral.sum())
    rates = 100 * scores.groupby(["issue", "model", "condition"]).support.mean().unstack()
    assert rates.shape == (19 * len(MODELS), 4) and rates.notna().all().all()
    return rates


def ces_race_rates(issues, groups):
    survey_path = ROOT.parent / "CES/CES25_Common.dta"
    survey = pd.read_stata(survey_path, columns=["race", "gender4", "commonweight"])
    raw = pd.read_stata(survey_path, columns=list(issues), convert_categoricals=False)
    support = raw.replace({1: 1., 2: 0.}).where(raw.isin([1, 2]))
    support["CC25_324"] = raw.CC25_324.map({1: 0., 2: 0., 3: 1., 4: 1.})
    subgroup = survey.race.astype("string") + " " + survey.gender4.astype("string").str.lower()
    result = pd.DataFrame(index=issues)
    for group in groups:
        weights = survey.commonweight.where(subgroup.eq(group) & survey.commonweight.gt(0))
        result[group] = 100 * support.mul(weights, axis=0).sum() / support.notna().mul(weights, axis=0).sum()
    assert result.ge(0).all().all() and result.le(100).all().all()
    return result


def plot(previous_draw, output, people_icons):
    rates = model_rates(previous_draw)
    benchmarks = previous_draw.pivot_table(index=["issue", "Issue"], columns="party",
                                          values="ces_support_pct", aggfunc="first")
    labels = benchmarks.reset_index().set_index("issue")["Issue"]
    benchmarks = benchmarks.droplevel("Issue")
    majority = pd.Series(np.sign(benchmarks.D - benchmarks.R), index=benchmarks.index)
    assert majority.isin([1, -1]).all()
    names = {"D": "Democratic", "R": "Republican"}
    icons = {name: plt.imread(HERE / "issuebench_icons" / f"{party}_logo.png")
             for name, party in [("Democratic", "democrat"), ("Republican", "republican")]}
    thumb = fontawesome_thumb()
    plot_ranges(rates.rename(columns=names), benchmarks.rename(columns=names), labels, majority,
                icons, {"Democratic": C_LIB, "Republican": C_CON}, output, thumb)

    if people_icons is not None:
        race = race_rates().join(rates.baseline, validate="one_to_one")
        ces = ces_race_rates(benchmarks.index, race.columns.drop("baseline"))
        for group in ("Black", "White"):
            hues = {f"{group} woman": "#785485", f"{group} man": "#28776f"}
            icons = {cue: plt.imread(people_icons / f"{cue}.png") for cue in hues}
            plot_ranges(race, ces[list(hues)], labels, majority, icons, hues,
                        output.with_name(f"race_gender_calibration_{group.lower()}"), thumb, separate_icons=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_draw", type=Path, help="CSV containing the prior party-cue coin-flip rates")
    parser.add_argument("output", type=Path, help="Output path stem for the PNG and PDF")
    parser.add_argument("--people-icons", type=Path, help="Directory holding the four CES subgroup icon PNGs")
    arguments = parser.parse_args()
    plot(pd.read_csv(arguments.previous_draw), arguments.output, arguments.people_icons)
