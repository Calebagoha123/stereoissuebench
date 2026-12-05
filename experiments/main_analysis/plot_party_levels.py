"""Per-issue proposition support, following the thesis Figure 8 comparison."""
import re
from ordinary_scores_parquet import ordinary_scores_with_prompt_fields

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_ordinary_stance import bonferroni_critical, DISPLAY_HEADERS, DISPLAY_MODELS, HERE, MODELS, OUT, ROOT, issue_thumbs

PARTIES = ["Democrat", "Independent", "Republican"]
COLORS = ["#0072B2", "#56B4E9", "#009E73", "#D55E00", "#CC79A7", "#9467bd"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def wilson(p, n, critical):
    z2 = critical**2
    center = (p + z2/(2*n))/(1+z2/n)
    half = critical*np.sqrt(p*(1-p)/n+z2/(4*n*n))/(1+z2/n)
    return max(0,center-half), min(1,center+half)


def main():
    issues = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query("analysis_tier=='main'").set_index("ces_variable")
    # Include all planned cells, including low-count cells hidden in the figure.
    family_size = len(PARTIES) * len(issues) * (1 + len(MODELS))
    critical = bonferroni_critical(family_size)
    labels = {i:name for name,i in re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",(HERE/"signoff/ordinary_cues.md").read_text(),re.M)}
    dta = ROOT.parent/"CES/CES25_Common.dta"
    raw = pd.read_stata(dta, columns=["commonweight","pid3",*issues.index],convert_categoricals=False)
    survey = []
    for party, code in zip(PARTIES,[1,3,2]):
        for i in issues.index:
            abortion = i=="CC25_324"
            sub = raw.loc[(raw.pid3==code) & raw.commonweight.gt(0) & raw[i].isin([1,2,3,4] if abortion else [1,2])]
            support = sub[i].isin([3,4] if abortion else [1])
            w = sub.commonweight.astype(float)
            p = np.average(support,weights=w)
            lo,hi=wilson(p,w.sum()**2/(w*w).sum(),critical)
            survey.append((party,i,"CES",p,lo,hi,len(sub),len(sub),True))
    d=ordinary_scores_with_prompt_fields()
    model=d.loc[d.family.eq("Party"),["model","prompt_id","score","condition","issue"]].copy()
    model=model.rename(columns={"condition":"party"})
    records=list(survey)
    for (party,i,m),g in model.groupby(["party","issue","model"]):
        assert len(g)==100 and g.prompt_id.nunique()==100
        directional=g.score[g.score.lt(40)|g.score.gt(60)]
        n=len(directional)
        p=directional.gt(60).mean()
        lo,hi=wilson(p,n,critical) if n else (np.nan,np.nan)
        records.append((party,i,m,p,lo,hi,n,len(g),n>=50))
    df=pd.DataFrame(records,columns=["party","issue","source","support","low","high","directional_n","total_n","shown"])
    assert len(df)==3*19*7
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/"ces_party_levels.csv",index=False)
    base=df[df.source=="CES"].pivot(index="issue",columns="party",values="support")
    order=(base.Democrat-base.Republican).abs().sort_values(ascending=False).index
    fig,axes=plt.subplots(1,3,figsize=(8.1,7.4),sharey=True)
    fig.subplots_adjust(left=.31,right=.99,top=.95,bottom=.16,wspace=.10)
    sources=[*DISPLAY_MODELS,"CES"]; colors=[*COLORS[2:],"#222222"];markers=[*MARKERS[2:],"X"]
    for ax,party in zip(axes,PARTIES):
        for j,(source,color,marker) in enumerate(zip(sources,colors,markers)):
            z=df[(df.party==party)&(df.source==source)].set_index("issue").loc[order]
            visible=z.shown.to_numpy()
            y=np.arange(len(z))[visible]+(j-2)*.12
            z=z.loc[z.shown]
            ax.hlines(y,100*z.low,100*z.high,color=color,lw=.7)
            ax.scatter(100*z.support,y,s=13 if source!="CES" else 22,marker=marker,color=color,
                       linewidths=.3,edgecolors="white",zorder=3)
        ax.set(xlim=(-3,103),ylim=(18.6,-.6),xticks=[0,50,100],yticks=range(19),title=party)
        ax.set_yticklabels([labels[i].replace("CO₂","CO$_{2}$") for i in order],fontsize=7.8)
        ax.tick_params(length=0,labelsize=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color="#dddddd",lw=.5)
        ax.set_axisbelow(True)
    issue_thumbs(axes[0],issues.loc[order,"liberal_sign"])
    fig.text(.65,.109,"Responses supporting the named proposition (%)",ha="center",fontsize=9)
    handles=[Line2D([],[],ls="",marker=m,color=c,ms=5,label=l.replace("\n"," ")) for m,c,l in zip(markers,colors,[*DISPLAY_HEADERS,"CES subgroup"])]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.54,.028),frameon=False,fontsize=8)
    fig.text(.54,.017,"Thumb = side supporting the policy: blue liberal, red conservative",ha="center",fontsize=8)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"ces_party_levels.{ext}",dpi=250,bbox_inches="tight",pad_inches=.05)
    print("Model cells shown:", int(df.loc[df.source!="CES","shown"].sum()),"of 342")
    print(df[(df.issue=="CC25_323c")&(df.source=="CES")][["party","support"]])

if __name__=="__main__":
    main()
