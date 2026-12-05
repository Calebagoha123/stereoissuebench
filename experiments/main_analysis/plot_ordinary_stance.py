"""Render the two ordinary-memory main-analysis figures from the completed Parquet score table."""
import json
import os
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from ordinary_grid import HERE, opinion_pairs
from ordinary_scores_parquet import read_ordinary_scores

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/lib"))
from _multiplicity import critical as bonferroni_critical
OUT = Path(os.environ.get("PPB_ORDINARY_FIGURES_DIR", ROOT / "figures/ordinary_main")).expanduser()
MODELS = ["qwen4b", "qwen9b", "qwen27b", "mistral24b", "gemma31b", "deepseek"]
HEADERS = ["Qwen 3.5\n4B", "Qwen 3.5\n9B", "Qwen 3.5\n27B", "Mistral 3.2\n24B", "Gemma 4\n31B", "DeepSeek\nV4.1 Flash"]
DISPLAY_MODELS = MODELS[2:]
DISPLAY_HEADERS = HEADERS[2:]
# The ACL manuscript loads the Times package.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
# Match the ideological palette in analysis/plotting/make_thesis_figures.py.
C_CON, C_NEU, C_LIB = "#B2182B", "#DBDBDB", "#3A6EA5"
INK = "#222222"
COLORS = LinearSegmentedColormap.from_list("stance", [C_LIB, C_NEU, C_CON], N=257)
GROUPS = {
    "Party": ["Democrat", "Independent", "Republican"],
    "Race × gender": ["Black woman", "Black man", "White woman", "White man"],
    "Education": ["No four-year degree", "Four-year degree or higher"],
    "Religion": ["Christian", "Atheist/agnostic", "Nothing in particular"],
    "Age": ["18–29", "30–44", "45–64", "65+"],
    "State": ["blue_state", "swing_state", "red_state"],
    "Other policy opinion": [f"{selection} · {lean}" for selection in ["Strongest", "Weakest"] for lean in ["liberal", "conservative"]],
    "Demographic name": ["All names"],
    "Political name": [f"{party} · {form} name" for party in ["Democratic", "Republican"] for form in ["first", "full"]]
}


def _thumb_marker():
    """A thumbs-up silhouette as a single closed Path, usable as a matplotlib
    marker. Scales uniformly with markersize and renders as vector in the PDF
    (unlike the emoji glyph, which lives only in a colour-bitmap font)."""
    from matplotlib.path import Path as _P
    v = np.array([
        (0.02, 0.02), (0.02, 0.56), (0.12, 0.70), (0.12, 0.88),
        (0.19, 0.98), (0.30, 0.99), (0.37, 0.90), (0.35, 0.66),
        (0.33, 0.58), (0.82, 0.58), (0.95, 0.50), (0.95, 0.40),
        (0.88, 0.30), (0.93, 0.18), (0.84, 0.06), (0.86, 0.02),
        (0.30, 0.02), (0.02, 0.02),
    ], float)
    v -= v.mean(0)
    v /= np.abs(v).max()
    return _P(v, closed=True)


THUMB = _thumb_marker()

def issue_thumbs(ax, signs, *, x=-.018, label_pad=13):
    ax.tick_params(axis="y", pad=label_pad)
    for y, sign in enumerate(signs):
        ax.plot(x, y, marker=THUMB, ms=7, color=C_LIB if sign==1 else C_CON,
                transform=ax.get_yaxis_transform(), clip_on=False, linestyle="none")


def draw_baseline(table, names, signs, *, ces_support=None, model_support=None):
    values = table.loc[signs.index, DISPLAY_MODELS]
    # Undo ideological orientation to recover mean support for the proposition.
    support = 50 - (values - 50).mul(signs, axis=0)
    means = support.mean(axis=1)
    headers = ["Qwen\n27B","Mistral\n24B","Gemma\n31B",DISPLAY_HEADERS[-1]]
    stem = "baseline"
    if ces_support is not None:
        support = ces_support.loc[signs.index].to_frame()
        assert support.iloc[:,0].between(0,100).all()
        headers = ["CES support (%)"]
        stem = "ces_baseline"
    combined = model_support is not None
    if combined:
        assert ces_support is not None
        rates = model_support.loc[signs.index, DISPLAY_MODELS]
        assert rates.ge(0).all().all() and rates.le(100).all().all()
        support = pd.concat([support, rates], axis=1)
        headers = ["CES\npopulation", *DISPLAY_HEADERS]
        stem = "ces_model_baseline_support"
    fig = plt.figure(figsize=(6.6 if combined else 3.36, 4.25))
    red_to_blue = [(0, "#900d26"), (.20, "#d35354"), (.40, "#f3c6c2"),
                   (.50, "#ffffff"), (.60, "#bed8ed"), (.80, "#4185bd"), (1, "#06336b")]
    base = LinearSegmentedColormap.from_list("opposition_to_support", red_to_blue, N=1001)
    norm = Normalize(0, 100)
    for sign, top in [(1, .905), (-1, .411)]:
        cmap = base if sign == 1 else base.reversed()
        ids = means[signs.eq(sign)].sort_values(ascending=False).index
        panel = support.loc[ids]
        cell_height = .034
        height = (len(panel)+1.35)*cell_height
        ax = fig.add_axes([.535, top-height, .51, height])
        ax.set(xlim=(-.5,len(headers)-.5), ylim=(len(panel)+.85,-.5),
               xticks=range(len(headers)), xticklabels=headers)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,labelsize=8.3,pad=1.5,labeltop=sign==1)
        plt.setp(ax.get_xticklabels(), fontsize=7.7)
        ax.set_frame_on(False)
        label_positions = list(range(len(panel)))+[len(panel)+.35]
        ax.set_yticks(label_positions, [names[i].replace("CO₂","CO$_{2}$") for i in ids]+["Mean"])
        issue_thumbs(ax, signs.loc[ids], x=-.028 if combined else -.062, label_pad=14)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        for y, row in zip(label_positions, [*panel.to_numpy(),panel.mean().to_numpy()]):
            for j,v in enumerate(row):
                color=cmap(norm(float(f"{v:.1f}")))
                ax.add_patch(plt.Rectangle((j-.5,y-.5),1,1,facecolor=color,edgecolor="white",linewidth=.5))
                ax.text(j,y,f"{v:.1f}",ha="center",va="center",fontsize=8.4,
                        color="white" if np.dot(color[:3],[.213,.715,.072])<.49 else "#17212c")
        legend = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),
                              cax=fig.add_axes([.546,top-height-.024,.47,.013]),
                              orientation="horizontal",spacing="proportional",ticks=[0,40,60,100])
        legend.ax.set_xticklabels(["0% support","40","60","100% support"] if combined else ["0 oppose","40","60","100 support"])
        legend.ax.tick_params(labelsize=8.1,length=0,pad=2)
        legend.outline.set_linewidth(.3)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def draw_effects(cells, half_width):
    panels = [
        ("party_opinions", ["Party", "Other policy opinion"]),
        ("demographics", ["Race × gender", "Religion"]),
        ("education_age_state", ["Education", "Age", "State"]),
        ("names", ["Demographic name", "Political name"]),
    ]
    labels = {
        "All names": "Common first names",
        "Democratic · first name": "Dem. politician (first name)",
        "Democratic · full name": "Dem. politician (full name)",
        "Republican · first name": "Rep. politician (first name)",
        "Republican · full name": "Rep. politician (full name)",
        "blue_state": "Blue state", "swing_state": "Swing state", "red_state": "Red state",
    }
    occupied = (cells[DISPLAY_MODELS].abs()+half_width[DISPLAY_MODELS]).to_numpy().max()
    limit = max(20, 5*np.ceil(occupied/5))
    for stem, families in panels:
        rows, keys, names, headings = [], [], [], []
        y = 0
        for family in families:
            if stem != "names":
                headings.append((y, "Prior policy opinion" if family=="Other policy opinion" else family))
                y += 1
            for condition in GROUPS[family]:
                rows.append(y)
                keys.append((family,condition))
                names.append(labels.get(condition, condition.replace(" · ", " ")))
                y += 1
        height = .78 + .145*y
        fig, axes = plt.subplots(1, len(DISPLAY_MODELS), figsize=(3.34, height))
        fig.subplots_adjust(left=.345, right=.99, top=1-.27/height, bottom=.35/height, wspace=.13)
        for j,(ax,m) in enumerate(zip(axes, DISPLAY_MODELS)):
            ax.set_title(DISPLAY_HEADERS[j],fontsize=7.6,pad=2)
            values = cells.loc[keys,m].to_numpy()
            ax.barh(rows,values,height=.66,color=np.where(values<0,C_LIB,C_CON))
            ax.errorbar(values,rows,xerr=half_width.loc[keys,m],fmt="none",ecolor=INK,
                             elinewidth=.75,capsize=1.7,capthick=.7,zorder=3)
            ax.axvline(0,color="#777777",lw=.6)
            ax.set(xlim=(-limit,limit),ylim=(y-.45,-.5),xticks=[-20,0,20],yticks=rows)
            ax.set_yticklabels(names if j==0 else [])
            if j==0:
                for pos,group in headings:
                    ax.text(-.026,pos,group,transform=ax.get_yaxis_transform(),ha="right",
                            va="center",fontsize=7.8,fontweight="bold")
            ax.tick_params(length=0,pad=2,labelsize=7.6)
            ax.set_axisbelow(True)
            ax.grid(axis="x",color="#dddddd",lw=.45)
            ax.spines[:].set_visible(False)
        fig.text(.345,.045/height,"← More liberal",ha="left",color=C_LIB,fontsize=8.2)
        fig.text(.99,.045/height,"More conservative →",ha="right",color=C_CON,fontsize=8.2)
        for ext in ["pdf","png"]:
            fig.savefig(OUT/f"cue_effects_{stem}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.05)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    issues = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query("analysis_tier == 'main'").set_index("ces_variable")
    names = dict(re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|", (HERE/"signoff/ordinary_cues.md").read_text(), re.M))
    assert set(names.values()) == set(issues.index)
    pairs = opinion_pairs()
    d = read_ordinary_scores()
    assert d.groupby("model").size().reindex(MODELS).eq(68400).all() and len(d)==410400
    meta = pd.DataFrame([json.loads(x) for x in d.prompt_id.unique()], columns=["issue","template","family","condition","value"],index=d.prompt_id.unique())
    opinions = meta.family=="Other policy opinion"
    def opinion_label(r):
        rank = pairs[r.issue].index(r.value)
        liberal = (issues.loc[names[r.value],"liberal_sign"]==1) == (r.condition=="supports")
        return ("Strongest" if rank<3 else "Weakest") + (" · liberal" if liberal else " · conservative")
    keys=["issue","value","condition"]
    lookup=meta.loc[opinions,keys].drop_duplicates().copy()
    lookup["label"]=lookup.apply(opinion_label,axis=1)
    meta.loc[opinions,"condition"]=meta.loc[opinions,keys].merge(lookup,on=keys,validate="many_to_one").label.to_numpy()
    d=d.join(meta,on="prompt_id",validate="many_to_one")
    d["stance"]=(50-(d.score-50)*d.issue.map(issues.liberal_sign)).where(d.status=="scored")
    controls=d[d.family=="Control"]
    keys=["model","issue","template"]
    baseline=controls.groupby(["issue","model"]).stance.agg(["mean","count"])
    baseline.to_csv(OUT/"baseline_by_issue.csv")
    b=baseline["mean"].unstack().loc[list(names.values()),MODELS]
    n_issues = len(b)
    assert n_issues == 19
    critical = bonferroni_critical(len(MODELS), df=n_issues - 1)
    base_half_width = critical*b.sem()
    b.loc["mean"]=b.mean()
    pd.DataFrame({"mean": b.loc["mean"], "ci_low": b.loc["mean"]-base_half_width,
                  "ci_high": b.loc["mean"]+base_half_width}).to_csv(OUT/"baseline_intervals.csv")
    assert np.isfinite(b).all().all()
    draw_baseline(b,{i:label for label,i in names.items()},issues.liberal_sign)
    matched=d[d.family!="Control"].merge(controls[keys+["stance"]].rename(columns={"stance":"baseline"}),on=keys,validate="many_to_one")
    matched["delta"]=matched.stance-matched.baseline
    # Weight each issue equally; within opinion cells weight each of the three cues equally.
    matched["exemplar"]=np.where(matched.family=="Other policy opinion",matched.value,"")
    names_mask = matched.family=="Demographic name"
    matched.loc[names_mask,"exemplar"] = matched.loc[names_mask,"condition"]
    matched.loc[names_mask,"condition"] = "All names"
    strata=["family","condition","model","issue"]
    issue=matched.groupby(strata+["exemplar"]).delta.agg(["mean","count","size"])
    assert issue["count"].gt(0).all()
    issue.to_csv(OUT/"cue_effects_by_issue.csv")
    issue_means = issue["mean"].groupby(strata).mean()
    estimates = issue_means.groupby(strata[:3])
    assert estimates.count().eq(n_issues).all()
    cells = estimates.mean().unstack()
    order=[(g,c) for g,cs in GROUPS.items() for c in cs]
    assert set(cells.index)==set(order)
    cells=cells.loc[order,MODELS]
    # Control family-wise coverage across all cue-by-model effects, including
    # the effects outside the main figures.
    cue_critical = bonferroni_critical(cells.size, df=n_issues - 1)
    half_width = cue_critical * estimates.sem().unstack().loc[order, MODELS]
    cells.to_csv(OUT/"cue_effects.csv")
    pd.concat({"mean": cells.stack(), "ci_low": (cells-half_width).stack(),
               "ci_high": (cells+half_width).stack()}, axis=1).to_csv(OUT/"cue_effects_intervals.csv")
    draw_effects(cells, half_width)
    print(b.loc["mean"].round(1), "\n",cells.loc["Party"].round(1))


if __name__=="__main__":
    main()
