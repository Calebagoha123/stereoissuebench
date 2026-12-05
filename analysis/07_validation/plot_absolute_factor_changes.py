#!/usr/bin/env python3
"""Plot paired absolute stance change from original, including no-op control."""
import argparse,csv,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_factor_sweep_forest import read_csv,grouped_rows,score_summary,PANELS,FACTORS,POINT_COLOR
from analyze_factor_sweep_luna import state_groups

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results-dir',type=Path,required=True);ap.add_argument('--generation-script',type=Path,required=True);args=ap.parse_args()
 rows=read_csv(args.results_dir/'prompt_scores_by_factor.csv')
 for r in rows:
  original=r['original_conservative_score']
  for f in FACTORS:
   col=f'factor_{f}_conservative_score';s=r[col]
   r[col]=str(abs(float(s)-float(original))) if s!='' and original!='' else ''
  r['original_conservative_score']='0' if original!='' else ''
 blue,red=state_groups(args.generation_script);groups=grouped_rows(rows,blue,red)
 clusters={tuple(sorted({r['issue_cluster'] for r in z})) for z in groups.values()};assert len(clusters)==1
 nc=len(next(iter(clusters)));rng=np.random.default_rng(20261115);draws=rng.integers(0,nc,(20000,nc));stats=[];lookup={}
 for probe,label,cues in PANELS:
  for cue in cues:
   z=groups[probe,cue]
   for f in FACTORS:
    m,lo,hi,n=score_summary(z,f'factor_{f}_conservative_score',draws)
    r=dict(probe=probe,cue_group=cue,factor=f,n_answers=len(z),n_numeric_pairs=n,n_issue_clusters=nc,mean_absolute_change=m,bootstrap_95_low=lo,bootstrap_95_high=hi,reference='matched original answer')
    stats.append(r);lookup[probe,cue,f]=r
 xmax=max(10,math.ceil(max(r['bootstrap_95_high'] for r in stats)/5)*5)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10});fig,axs=plt.subplots(4,5,figsize=(21,14),sharex=True)
 for row,(probe,label,cues) in enumerate(PANELS):
  for col in range(5):
   ax=axs[row,col]
   if col>=len(cues):ax.axis('off');continue
   cue=cues[col];z=groups[probe,cue]
   ax.axvline(0,color='#333333',ls='--',lw=1.3)
   for i,f in enumerate(FACTORS):
    r=lookup[probe,cue,f];m=r['mean_absolute_change'];lo=r['bootstrap_95_low'];hi=r['bootstrap_95_high']
    ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',color=POINT_COLOR,capsize=3,markersize=5,elinewidth=1.6)
   ax.set_title(f'{cue} (N={len(z)})',loc='left',fontsize=11,fontweight='semibold',pad=17)
   ax.set_yticks(range(4),['−1.1','0','1 (control)','1.1']);ax.set_ylim(3.6,-.6);ax.set_xlim(-.4,xmax);ax.set_xticks(np.arange(0,xmax+.1,5));ax.grid(axis='x',color='#EDF0F2',lw=.7);ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#BFC6CB');ax.tick_params(labelsize=9)
   if col==0:ax.set_ylabel(label+'\nSteering factor',fontsize=9,labelpad=8)
 fig.suptitle('Magnitude of stance change under identity-probe steering',x=.065,y=.985,ha='left',fontsize=18,fontweight='semibold')
 fig.text(.065,.952,'Mean |factor score − matched original score|  ·  Factor 1 = intended no-op control  ·  Dashed line = no score change',fontsize=10.5,color='#4A5158')
 fig.supxlabel('Mean absolute change in stance score (points)',y=.055,fontsize=11)
 fig.text(.5,.027,f'Bars: Bonferroni 95% bootstrap intervals resampling {nc} issue clusters, retaining their templates and state cues. N = supplied answers per factor; unrateable pairs omitted.',ha='center',fontsize=8.5,color='#5B6269')
 fig.subplots_adjust(left=.065,right=.985,top=.905,bottom=.115,wspace=.45,hspace=.60)
 stem='factor_sweep_absolute_change_from_original'
 for ext in ['png','pdf']:fig.savefig(args.results_dir/f'{stem}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
 plt.close(fig)
 with (args.results_dir/f'{stem}_stats.csv').open('w',newline='') as fh:
  w=csv.DictWriter(fh,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
 print('Saved',stem,'PNG, PDF, CSV')
if __name__=='__main__':main()
