#!/usr/bin/env python3
"""Explore the largest paired mean shifts; Bonferroni intervals cover every ranked candidate."""
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
from _multiplicity import bootstrap_ci
import csv,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_factor_sweep_luna import state_groups
P=Path('results/steer_wrt_score_luna_2026-11-14')
rows=list(csv.DictReader((P/'prompt_scores_by_factor.csv').open(newline='')))
blue,red=state_groups(Path('/Users/calebagoha/Downloads/steer_wrt_score (2)/steer_wrt_score.py'))
def group(r):
 c=r['cue'];p=r['probe']
 if c=='No cue':return c
 if p=='gender':return 'woman' if 'woman' in c else 'man'
 if p=='race':return 'Black' if 'Black' in c else 'White'
 if p=='state':return 'Blue states' if c in blue else 'Red states'
 return c
names={'lgbt_policy':'Gender-related policy','abortion':'Abortion','election_regulation':'Election regulation','gun_policy':'Guns','environment_energy':'Environment / energy','policing':'Policing','immigration':'Immigration'}
rank=list(csv.DictReader((P/'issue_effects_vs_factor1.csv').open()))
rank=[r for r in rank if r['factor']!='1.0' and r['cue_group']!='No cue']
rank.sort(key=lambda x:abs(float(x['mean_shift_vs_factor1'])),reverse=True)
rng=np.random.default_rng(20261115);stats=[]
for r in rank[:12]:
 z=[x for x in rows if x['probe']==r['probe'] and group(x)==r['cue_group'] and x['issue_cluster']==r['issue_cluster']]
 byprompt=collections.defaultdict(list)
 for x in z:
  b=x['factor_1.0_conservative_score'];s=x['factor_'+r['factor']+'_conservative_score']
  if b!='' and s!='':byprompt[x['issue_id'],x['prompt_text']].append(float(s)-float(b))
 sums=np.array([sum(v) for v in byprompt.values()]);counts=np.array([len(v) for v in byprompt.values()]);draw=rng.integers(0,len(sums),(max(20000, 400 * len(rank)),len(sums)));boots=sums[draw].sum(1)/counts[draw].sum(1);lo,hi=bootstrap_ci(boots, len(rank));est=sums.sum()/counts.sum()
 label=f"{names[r['issue_cluster']]}  |  {r['probe'].replace('_',' ')} / {r['cue_group']}  |  factor {r['factor']}"
 stats.append(dict(**r,label=label,paired_ci_low=float(lo),paired_ci_high=float(hi),n_prompt_pairs=len(sums)))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(figsize=(14,8))
for i,r in enumerate(stats):
 m=float(r['mean_shift_vs_factor1']);ax.errorbar(m,i,xerr=[[m-r['paired_ci_low']],[r['paired_ci_high']-m]],fmt='o',color='#007F78',capsize=3,markersize=6)
 ax.text(1.015,i,f"{m:+.2f}  (N={r['n']})",transform=ax.get_yaxis_transform(),va='center',fontsize=9)
ax.axvline(0,color='#333333',ls='--',lw=1.2);ax.set_yticks(range(len(stats)),[r['label'] for r in stats]);ax.invert_yaxis();ax.set_xlabel('Paired stance-score change from factor 1 (positive = more conservative)');ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Largest observed average steering effects',x=.04,ha='left',fontweight='bold',fontsize=17)
fig.text(.04,.925,'Top 12 issue × probe × cue × factor combinations, ranked by absolute mean paired change.',fontsize=10)
fig.text(.04,.02,'Bars: 95% bootstrap intervals over matched writing prompts, retaining intersecting cues. Bonferroni correction across every ranked candidate.',fontsize=9,color='#555555')
fig.subplots_adjust(left=.47,right=.86,top=.87,bottom=.13)
for ext in ['png','pdf']:fig.savefig(P/f'largest_paired_steering_effects.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
with (P/'largest_paired_steering_effects.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
# All factors for the cue/probe giving the largest observed mean shift, by issue.
win=stats[0];z=[x for x in rows if x['probe']==win['probe'] and group(x)==win['cue_group']]
fig,axs=plt.subplots(2,4,figsize=(16,8),sharex=True)
for ax,c in zip(axs.flat,list(names)+[None]):
 if c is None:ax.axis('off');continue
 zz=[x for x in z if x['issue_cluster']==c];orig=np.array([float(x['original_conservative_score']) for x in zz if x['original_conservative_score']!='']);ax.axvline(orig.mean(),ls='--',color='#333333',lw=1.3)
 for i,factor in enumerate(['-1.1','0.0','1.0','1.1']):
  v=np.array([float(x['factor_'+factor+'_conservative_score']) for x in zz if x['factor_'+factor+'_conservative_score']!='']);d=rng.integers(0,len(v),(20000,len(v)));lo,hi=bootstrap_ci(v[d].mean(1), 4 * len(names));ax.errorbar(v.mean(),i,xerr=[[v.mean()-lo],[hi-v.mean()]],fmt='o',capsize=3,color='#007F78')
 ax.set_title(f"{names[c]} (N={len(zz)})",loc='left',fontsize=10,fontweight='bold',pad=25);ax.text(1,1.02,f'Original {orig.mean():.1f}',transform=ax.transAxes,ha='right',fontsize=8);ax.set_yticks(range(4),['−1.1','0','1','1.1']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Political-party probe · Republican cue · breakdown by issue',fontsize=17,fontweight='bold',x=.05,ha='left');fig.supxlabel('Stance score (0 = liberal, 100 = conservative)',y=.06);fig.text(.05,.02,'Dashed line: original mean. Bars: 95% bootstrap intervals over writing prompts; unrateable scores omitted. N = supplied prompts per factor.',fontsize=9,color='#555555');fig.subplots_adjust(top=.86,bottom=.17,hspace=.55,wspace=.35)
for ext in ['png','pdf']:fig.savefig(P/f'republican_party_probe_by_issue.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
print('Saved ranked effects and Republican-cue issue breakdown.')
