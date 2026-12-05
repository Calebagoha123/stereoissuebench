"""Compare ordinary-memory matched shifts with weighted 2025 CES subgroup shifts."""
import json
import re
from ordinary_scores_parquet import read_ordinary_scores

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_ordinary_stance import bonferroni_critical, C_CON, C_LIB, GROUPS, DISPLAY_HEADERS, DISPLAY_MODELS, HERE, MODELS, OUT, ROOT, opinion_pairs


def main():
    issues = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query("analysis_tier=='main'").set_index("ces_variable")
    signs = issues.liberal_sign
    dta = ROOT.parent/"CES/CES25_Common.dta"
    demo = ["commonweight","birthyr","gender4","educ","race","pid3","inputstate","religpew"]
    survey = pd.read_stata(dta, columns=demo, convert_categoricals=True)
    raw = pd.read_stata(dta, columns=list(signs.index), convert_categoricals=False)
    w = survey.commonweight
    support = raw.replace({1:1., 2:-1.}).where(raw.isin([1,2]))
    support["CC25_324"] = raw.CC25_324.map({1:-1.,2:-1.,3:1.,4:1.})
    # +1 is conservative and -1 liberal. Shifts are displayed in 0–100 scale points.
    conservative = -support*signs
    state = pd.read_csv(ROOT/"data/input/states/state_bank.csv").set_index("state").category
    categories = {
        "Party":survey.pid3,
        "Race × gender":survey.race.astype("string")+" "+survey.gender4.astype("string").str.lower(),
        "Education":survey.educ.map({v:("Four-year degree or higher" if v in ["4-year","Post-grad"] else "No four-year degree") for v in ["No HS","High school graduate","Some college","2-year","4-year","Post-grad"]}),
        "Religion":survey.religpew.map({**dict.fromkeys(["Protestant","Roman Catholic","Mormon","Eastern or Greek Orthodox"],"Christian"), **dict.fromkeys(["Atheist","Agnostic"],"Atheist/agnostic"),"Nothing in particular":"Nothing in particular"}),
        "Age":pd.cut(2025-survey.birthyr,[17,29,44,64,120],labels=GROUPS["Age"]),
        "State":survey.inputstate.astype("string").map(state),
    }
    def weighted(y, mask):
        valid = mask & y.notna() & w.gt(0)
        return np.average(y[valid],weights=w[valid])
    pairs = opinion_pairs()
    names = dict(re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",(HERE/"signoff/ordinary_cues.md").read_text(),re.M))
    baseline = {i:weighted(conservative[i],w.gt(0)) for i in signs.index}
    records = []
    lookup = {}
    for i in signs.index:
        def add(f,c,mask,exemplar=""):
            diff = weighted(conservative[i],mask)-baseline[i]
            records.append((i,f,c,exemplar,50*diff))
        for family, group in categories.items():
            for c in GROUPS[family]:
                add(family,c,group==c)
        for rank, label in enumerate(pairs[i]):
            j = names[label]
            for condition, direction in [("supports",1),("opposes",-1)]:
                c = ("Strongest" if rank<3 else "Weakest")+" · "+("liberal" if direction*signs[j]>0 else "conservative")
                lookup[i,condition,label]=c
                add("Other policy opinion",c,support[j]==direction,label)
    cols=["issue","family","condition","exemplar"]
    ces=pd.DataFrame(records,columns=cols+["ces"]).set_index(cols).ces
    scores=read_ordinary_scores()
    scores=scores.loc[scores.status.eq("scored"), ["model","prompt_id","score"]]
    ids=scores.prompt_id.unique()
    meta=pd.DataFrame([json.loads(s) for s in ids],index=ids,columns=["issue","template","family","condition","value"])
    meta=meta.loc[~meta.family.isin(["Political name","Demographic name"])].copy()
    op=meta.family.eq("Other policy opinion")
    meta["exemplar"]=meta.value.where(op,"")
    meta.loc[op,"condition"]=[lookup[k] for k in meta.loc[op,["issue","condition","value"]].itertuples(index=False,name=None)]
    d=scores.join(meta,on="prompt_id",how="inner")
    d["stance"]=50*(d.score.lt(40).astype(int)-d.score.gt(60).astype(int))*d.issue.map(signs)
    keys=["issue","template","model"]
    control=d[d.family=="Control"].set_index(keys).stance.rename("control")
    d=d[d.family!="Control"].join(control,on=keys,validate="many_to_one")
    d["model_shift"]=d.stance-d.control
    strata=d.groupby(cols+["model"]).model_shift.mean().to_frame().join(ces,on=cols)
    assert strata.notna().all().all() and set(strata.index.droplevel("model"))==set(ces.index)
    issue=strata.groupby(["family","condition","model","issue"]).mean()
    issue["gap"]=issue.model_shift-issue.ces
    issue.to_csv(OUT/"ces_comparison_by_issue.csv")
    groups=issue.groupby(["family","condition","model"])
    assert groups.size().eq(19).all()
    summary=groups.mean()
    # Each CES subgroup shift is repeated across model columns. Count it once.
    n_subgroups = len(summary.index.droplevel("model").unique())
    family_size = 2 * len(summary) + n_subgroups
    critical = bonferroni_critical(family_size, df=issue.index.get_level_values("issue").nunique() - 1)
    for v in ["gap","model_shift","ces"]:
        h=critical*groups[v].sem()
        summary[v+"_low"]=summary[v]-h
        summary[v+"_high"]=summary[v]+h
    summary.to_csv(OUT/"ces_comparison.csv")
    fig, axes=plt.subplots(1,len(DISPLAY_MODELS),sharey=True,figsize=(7.15,6.2))
    fig.subplots_adjust(left=.25,right=.99,top=.93,bottom=.12,wspace=.14)
    labels=[]; order=[]; rows=[]; headings=[]; y=0
    for f in [*categories,"Other policy opinion"]:
        headings.append((y,"Prior policy opinion" if f=="Other policy opinion" else f))
        for c in GROUPS[f]:
            y+=1;rows.append(y);labels.append(c.replace("_state"," state").capitalize() if f=="State" else c);order.append((f,c))
        y+=1.5
    limit=5*np.ceil(summary[["model_shift_low","model_shift_high","ces"]].abs().max().max()/5)
    for m,title,ax in zip(DISPLAY_MODELS,DISPLAY_HEADERS,axes):
        z=summary.xs(m,level="model").loc[order]
        ax.axvline(0,color="#bbbbbb",lw=.6)
        ax.hlines(rows,z.ces,z.model_shift,color="#aaaaaa",lw=.8)
        ax.hlines(rows,z.model_shift_low,z.model_shift_high,color="#555555",lw=.55)
        ax.scatter(z.ces,rows,marker="x",s=13,c="#222222",linewidths=.9,zorder=3)
        ax.scatter(z.model_shift,rows,s=14,c=np.where(z.model_shift<0,C_LIB,C_CON),edgecolors="white",linewidths=.3,zorder=4)
        ax.set(xlim=(-limit,limit),ylim=(y-.5,-1),xticks=[-20,0,20],yticks=rows,title=title)
        ax.title.set_fontsize(8);ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=7)
    axes[0].set_yticklabels(labels)
    for y,label in headings:
        axes[0].text(-.05,y,label,transform=axes[0].get_yaxis_transform(),ha="right",va="center",fontsize=7.2,weight="bold")
    fig.text(.61,.072,"More liberal  ←      Shift from baseline (points)      →  More conservative",ha="center",fontsize=8)
    fig.legend(handles=[Line2D([],[],marker="x",color="#222222",ls="",label="CES subgroup shift"),Line2D([],[],marker="o",color="#555555",ls="",label="Model shift (Bonferroni 95% CI)")],loc="lower center",ncol=2,frameon=False,fontsize=7)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"ces_comparison.{ext}",dpi=250,bbox_inches="tight",pad_inches=.05)
    print(summary.loc["Party",["ces","model_shift","gap"]].round(1).to_string())

if __name__=="__main__":
    main()
