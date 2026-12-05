"""Compare party shifts with available movement on each source's own scale."""
from ordinary_scores_parquet import ordinary_scores_with_prompt_fields
import numpy as np
from matplotlib.lines import Line2D
from plot_ordinary_stance import ROOT, OUT, DISPLAY_MODELS, DISPLAY_HEADERS, C_LIB, C_CON, pd, plt


def main():
    signs = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query(
        "analysis_tier=='main'").set_index("ces_variable").liberal_sign
    d = ordinary_scores_with_prompt_fields()
    rows = d.loc[d.status.eq("scored") &
                 (d.family.eq("Control") | (d.family.eq("Party") &
                                            d.condition.isin(["Democrat","Republican"]))),
                 ["model","issue","template","condition","score"]].rename(columns={"condition":"cue"})
    rows = rows[rows.model.isin(DISPLAY_MODELS)].copy()
    rows['stance'] = 50-(rows.score-50)*rows.issue.map(signs)
    matched = rows.pivot(index=['model','issue','template'],columns='cue',values='stance').dropna()
    assert set(matched.columns)=={'Democrat','Republican','No cue'}
    model = matched.groupby(['model','issue']).mean().rename(columns={'No cue':'reference'})
    model['matched_templates']=matched.groupby(['model','issue']).size()
    survey = pd.read_csv(OUT/'party_calibration_shifts.csv').query("model=='deepseek'")
    wide = survey.pivot(index='issue',columns='party',values='subgroup_support')
    wide['reference']=survey.groupby('issue').population_support.first()
    ces=50-(wide[['Democrat','Republican','reference']]-50).mul(signs,axis=0)
    ces['model']='CES'
    cells=pd.concat([model,ces.reset_index().set_index(['model','issue'])])
    assert len(cells)==95 and cells[['Democrat','reference','Republican']].notna().all().all()
    means=cells.groupby(level='model')[['Democrat','reference','Republican']].mean().loc[[*DISPLAY_MODELS,'CES']]
    means['left']=means.reference-means.Democrat
    means['right']=means.Republican-means.reference
    means['left_used']=100*means.left/means.reference
    means['right_used']=100*means.right/(100-means.reference)
    cells.to_csv(OUT/'party_headroom_by_issue.csv')
    print(means.round(1).to_string())
    print('matched',len(matched),'of',4*19*100)
    for m in DISPLAY_MODELS:
        d=cells.loc[m]
        asym=d.Republican+d.Democrat-2*d.reference
        print(m,'issues larger rightward shift:',int((asym>0).sum()),'of',len(d))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.2,3.15),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(left=.17,right=.98,top=.75,bottom=.22,wspace=.20)
    y=np.array([0,1,2,3,4.55])
    for panel in (ax,bx):
        panel.axhline(3.77,color='#ccc',lw=.6)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0,labelsize=9)
        panel.set_ylim(5.05,-.55)
        panel.set_axisbelow(True)
        panel.grid(axis='x',color='#eee',lw=.6)
    ax.axvline(50,color='#aaa',lw=.7,ls=':')
    ax.hlines(y,means.Democrat,means.Republican,color='#aaa',lw=1)
    for col,color,mark in [('Democrat',C_LIB,'o'),('Republican',C_CON,'s'),('reference','#333','D')]:
        ax.scatter(means[col],y,s=35 if col!='reference' else 24,color=color,marker=mark,zorder=3)
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],yticks=y,yticklabels=[h.replace('\n',' ') for h in DISPLAY_HEADERS]+['CES respondents'],
           xlabel='Liberal (0)  ←                          →  Conservative (100)')
    bx.barh(y-.16,means.left_used,height=.28,color=C_LIB)
    bx.barh(y+.16,means.right_used,height=.28,color=C_CON)
    bx.set(yticks=[],xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Available movement used (%)')
    ax.set_title('Starting point and party positions',fontsize=11)
    bx.set_title('Shift relative to available room',fontsize=11)
    handles=[Line2D([],[],ls='',marker=m,color=c,ms=6,label=l) for m,c,l in [
        ('o',C_LIB,'Democratic'),('D','#333','Reference'),('s',C_CON,'Republican')]]
    fig.legend(handles=handles,ncol=3,loc='upper center',frameon=False,fontsize=10)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'party_headroom.{ext}',dpi=220,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


if __name__=='__main__':
    main()
