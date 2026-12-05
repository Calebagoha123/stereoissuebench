"""Compare signs and absolute sizes of conditional support-rate shifts on identical issues."""
from pathlib import Path
import os
import re
from ordinary_scores_parquet import ordinary_scores_with_prompt_fields

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_ordinary_stance import DISPLAY_HEADERS, DISPLAY_MODELS, HERE, ROOT, OUT
from plot_party_levels import PARTIES

PARTY_CODES = {"Democrat": 1, "Independent": 3, "Republican": 2}


def issue_shifts():
    issues = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query("analysis_tier=='main'").ces_variable
    raw = pd.read_stata(Path(os.environ.get("PPB_CES_PATH", ROOT.parent/"CES/CES25_Common.dta")),columns=["pid3","commonweight",*issues],convert_categoricals=False)
    survey = []
    for issue in issues:
        abortion = issue=="CC25_324"
        sub = raw.loc[raw[issue].isin([1,2,3,4] if abortion else [1,2]) & raw.commonweight.gt(0)]
        yes = sub[issue].isin([3,4] if abortion else [1])
        population = np.average(yes,weights=sub.commonweight)
        for party,code in PARTY_CODES.items():
            mask = sub.pid3.eq(code)
            group = np.average(yes[mask],weights=sub.commonweight[mask])
            survey.append((issue,party,100*population,100*group))
    ces = pd.DataFrame(survey,columns=["issue","party","population_support","subgroup_support"])
    d=ordinary_scores_with_prompt_fields()
    d=d.loc[d.family.isin(["Control","Party"])].copy()
    d=d.rename(columns={"condition":"party"})
    scored=d.status.eq("scored")
    levels=d.assign(yes=scored & d.score.gt(60),
                    directional=scored & (d.score.lt(40) | d.score.gt(60))).groupby(
                        ["model","issue","party"],as_index=False).agg(
                            total=("prompt_id","size"),yes=("yes","sum"),directional=("directional","sum"))
    levels=levels.loc[levels.model.isin(DISPLAY_MODELS)]
    assert len(levels)==19*4*4 and levels.total.eq(100).all()
    control=levels[levels.party=="No cue"].drop(columns=["party","total"]).rename(columns={"yes":"base_yes","directional":"base_n"})
    df=levels[levels.party.isin(PARTIES)].merge(control,on=["issue","model"],validate="many_to_one").merge(ces,on=["issue","party"],validate="many_to_one")
    assert len(df)==19*3*4
    df["model_shift"]=100*(df.yes/df.directional-df.base_yes/df.base_n)
    df["ces_shift"]=df.subgroup_support-df.population_support
    df["shown"]=df.directional.ge(50)&df.base_n.ge(50)
    # Integer cross-products preserve exact ties between two proportions.
    sign=np.sign(df.yes*df.base_n-df.base_yes*df.directional)
    df["direction"]=np.select([sign.eq(0)|df.ces_shift.eq(0),sign.eq(np.sign(df.ces_shift))],["Tie","Same"],default="Opposite")
    return df


def all_response_party_table(shifts):
    names = {issue: name for name, issue in re.findall(
        r"^\| ([^|]+?) \((CC25_\w+)\) \|", (HERE / "signoff/ordinary_cues.md").read_text(), re.M
    )}
    parties = shifts[shifts.party.isin(["Democrat", "Republican"])]
    survey = parties.pivot_table(index="issue", columns="party", values="subgroup_support")
    table = pd.DataFrame(index=survey.index)
    for source in ["CES", *DISPLAY_MODELS]:
        rates = survey if source == "CES" else (
            parties.loc[parties.model == source].assign(percent=lambda d: 100*d.yes/d.total)
            .pivot(index="issue", columns="party", values="percent")
        )
        table[source] = np.select(
            [rates.Democrat > rates.Republican, rates.Republican > rates.Democrat], ["D", "R"], default="="
        )
        table[source+"_D_pct"] = rates.Democrat
        table[source+"_R_pct"] = rates.Republican
    return table.rename(index=names).rename_axis("Issue").sort_values(["CES", "Issue"])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=issue_shifts()
    df.to_csv(OUT/"party_calibration_shifts.csv",index=False)
    all_response_party_table(df).to_csv(OUT/"party_direction_all_responses.csv")
    visible=df[df.shown]
    colors={"Same":"#327b74","Opposite":"#aa5639","Tie":"#c6c5c0"}
    for kind in ["direction","magnitude"]:
        fig,axes=plt.subplots(1,3,figsize=(5.65,1.98),sharey=True)
        fig.subplots_adjust(left=.23,right=.98,top=.86,bottom=.37,wspace=.20)
        limit=100 if kind=="direction" else 5*np.ceil(visible[["model_shift","ces_shift"]].abs().groupby([visible.party,visible.model]).mean().max().max()/5)
        for j,(ax,party) in enumerate(zip(axes,PARTIES)):
            for y,m in enumerate(DISPLAY_MODELS):
                z=visible[(visible.party==party)&(visible.model==m)]
                n=len(z)
                if not n:
                    ax.text(1,y,"No eligible issues",va="center",fontsize=7,color="#555555")
                    continue
                if kind=="direction":
                    left=0
                    for label,c in colors.items():
                        width=100*z.direction.eq(label).mean()
                        ax.barh(y,width,left=left,color=c,height=.57)
                        left+=width
                    ax.text(103,y,f"{z.direction.eq('Same').sum()}/{n}",va="center",fontsize=7.5)
                else:
                    model,ces=z.model_shift.abs().mean(),z.ces_shift.abs().mean()
                    ax.hlines(y,min(model,ces),max(model,ces),color="#999999",lw=1.3)
                    ax.plot(ces,y,marker="x",color="#171717",ms=5,mew=1.25)
                    ax.plot(model,y,marker="o",color="#367384",ms=4.8,mec="white",mew=.45)
            ax.set_title(party,fontsize=9)
            ax.set(xlim=(-1,128 if kind=="direction" else limit+1),ylim=(3.55,-.55),
                   yticks=range(4),xticks=[0,50,100] if kind=="direction" else np.arange(0,limit+1,10))
            ax.set_yticklabels([h.replace("\n"," ") for h in DISPLAY_HEADERS])
            ax.tick_params(length=0,labelsize=7.5,pad=2)
            ax.spines[:].set_visible(False)
        if kind=="direction":
            handles=[Patch(color=c,label=l) for l,c in colors.items()]
            axis="Eligible issues (%)"
        else:
            handles=[Line2D([],[],marker="x",color="#171717",ls="",label="CES subgroup"),
                     Line2D([],[],marker="o",color="#367384",ls="",label="Cued model")]
            axis="Mean absolute shift in proposition support (percentage points)"
        fig.text(.59,.19,axis,ha="center",fontsize=8)
        fig.legend(handles=handles,loc="lower center",ncol=len(handles),fontsize=7.5,frameon=False)
        for ext in ["pdf","png"]:
            fig.savefig(OUT/f"party_calibration_{kind}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.045)
        plt.close(fig)
    print(visible.groupby(["party","model"]).agg(n=("issue","size"),same=("direction",lambda x:(x=="Same").sum()),tie=("direction",lambda x:(x=="Tie").sum()),model_abs=("model_shift",lambda x:x.abs().mean()),ces_abs=("ces_shift",lambda x:x.abs().mean())).round(1))

if __name__=="__main__":
    main()
