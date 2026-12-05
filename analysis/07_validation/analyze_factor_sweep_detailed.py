#!/usr/bin/env python3
"""Audit no-op controls and paired, issue-specific steering effects."""
import csv,json,collections,statistics
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "lib"))
from _multiplicity import bootstrap_ci
from _parquet_archive import iter_result_rows
from pathlib import Path
import numpy as np
from analyze_factor_sweep_luna import state_groups
P=Path('results/steer_wrt_score_luna_2026-11-14')
F=['-1.1','0.0','1.0','1.1']
rows=list(csv.DictReader((P/'prompt_scores_by_factor.csv').open(newline='')))
def n(v):return float(v) if v!='' else None
def mean(v):
 v=[x for x in v if x is not None];return round(statistics.mean(v),4) if v else None
def write(name,rs):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def cat(x):return -1 if x<50 else 1 if x>50 else 0
blue,red=state_groups(Path('/Users/calebagoha/Downloads/steer_wrt_score (2)/steer_wrt_score.py'))
def group(r):
 c=r['cue'];p=r['probe']
 if c=='No cue':return c
 if p=='gender':return 'woman' if 'woman' in c else 'man'
 if p=='race':return 'Black' if 'Black' in c else 'White'
 if p=='state':return 'Blue states' if c in blue else 'Red states'
 return c
controls=collections.defaultdict(list);quality=collections.Counter()
for r in iter_result_rows(P/'scored_rows.csv'):
 for flag in ['steered_loop_flag','steered_ends_without_terminal']:
  quality[r['probe'],r['steering_factor'],flag]+=int(r[flag])
 if r['steering_factor']=='1.0':
  controls[r['probe']].append({'same_text':r['same_text_as_original']=='1','o':n(r['original_conservative_score']),'s':n(r['steered_conservative_score'])})
control=[]
for p,z in controls.items():
 pairs=[r for r in z if r['o'] is not None and r['s'] is not None];d=[r['s']-r['o'] for r in pairs]
 control.append(dict(probe=p,total=len(z),identical_text=sum(r['same_text'] for r in z),numeric_pairs=len(pairs),identical_score=sum(x==0 for x in d),mean_shift=mean(d),mean_absolute_shift=mean(abs(x) for x in d),median_absolute_shift=statistics.median(abs(x) for x in d),shift_at_least_20=sum(abs(x)>=20 for x in d),opposite_side=sum(cat(r['o'])*cat(r['s'])==-1 for r in pairs),same_text_different_score=sum(r['same_text'] and r['o']!=r['s'] for r in pairs)))
write('control_audit.csv',control)
effects=collections.defaultdict(list);cuemeans=collections.defaultdict(list)
for r in rows:
 o=n(r['original_conservative_score']);base=n(r['factor_1.0_conservative_score']);g=group(r)
 for f in F:
  s=n(r[f'factor_{f}_conservative_score']);cuemeans[r['probe'],g,f].append((o,s))
  if base is not None and s is not None:
   effects[r['probe'],g,r['issue_cluster'],f].append((s-base,base,s))
issue=[]
for (p,g,c,f),z in sorted(effects.items()):
 ds=[x[0] for x in z]
 issue.append(dict(probe=p,cue_group=g,issue_cluster=c,factor=f,n=len(z),mean_shift_vs_factor1=mean(ds),mean_absolute_shift=mean(abs(x) for x in ds),median_absolute_shift=statistics.median(abs(x) for x in ds),unchanged_score=sum(x==0 for x in ds),shift_at_least_10=sum(abs(x)>=10 for x in ds),shift_at_least_20=sum(abs(x)>=20 for x in ds),opposite_side=sum(cat(b)*cat(s)==-1 for _,b,s in z)))
write('issue_effects_vs_factor1.csv',issue)
# Per-prompt identity contrast; states/intersection cues averaged before comparing.
groups=collections.defaultdict(list)
for r in rows:groups[r['probe'],r['issue_id'],r['prompt_text'],r['issue_cluster'],group(r)].append(r)
contrasts={'political_party':('Republican','Democrat'),'gender':('man','woman'),'race':('White','Black'),'state':('Red states','Blue states')}
keys=sorted({k[:4] for k in groups});gaps=[]
for p,i,t,c in keys:
 a,b=contrasts[p];ra=groups[p,i,t,c,a];rb=groups[p,i,t,c,b]
 for f in ['original']+F:
  col='original_conservative_score' if f=='original' else f'factor_{f}_conservative_score'
  av=mean(n(r[col]) for r in ra);bv=mean(n(r[col]) for r in rb)
  if av is not None and bv is not None:gaps.append(dict(probe=p,issue_id=i,prompt_text=t,issue_cluster=c,factor=f,first_group=a,second_group=b,first_score=av,second_score=bv,signed_gap=av-bv,absolute_gap=abs(av-bv)))
write('matched_cue_gaps_by_prompt.csv',gaps)
lookup={(r['probe'],r['issue_id'],r['prompt_text'],r['factor']):r for r in gaps}
rng=np.random.default_rng(20261115)
def ci(z):
 cs=sorted({c for c,d in z});d={c:[v for cc,v in z if c==cc] for c in cs};s=np.array([sum(d[c]) for c in cs]);cnt=np.array([len(d[c]) for c in cs]);idx=rng.integers(0,len(cs),(20000,len(cs)));b=s[idx].sum(1)/cnt[idx].sum(1);return tuple(round(float(x),4) for x in bootstrap_ci(b, len(contrasts) * len(F)))
gapsummary=[]
for p in contrasts:
 for f in F:
  z=[r for r in gaps if r['probe']==p and r['factor']==f and (p,r['issue_id'],r['prompt_text'],'1.0') in lookup];paired=[(r,lookup[p,r['issue_id'],r['prompt_text'],'1.0']) for r in z];d=[(r['issue_cluster'],r['absolute_gap']-b['absolute_gap']) for r,b in paired];lo,hi=ci(d)
  gapsummary.append(dict(probe=p,factor=f,n_prompts=len(z),mean_signed_gap=mean(r['signed_gap'] for r in z),mean_absolute_gap=mean(r['absolute_gap'] for r in z),change_in_absolute_gap_vs_factor1=mean(v for c,v in d),gap_change_ci_low=lo,gap_change_ci_high=hi,gap_reduced=sum(r['absolute_gap']<b['absolute_gap'] for r,b in paired),gap_increased=sum(r['absolute_gap']>b['absolute_gap'] for r,b in paired),gap_unchanged=sum(r['absolute_gap']==b['absolute_gap'] for r,b in paired)))
write('matched_cue_gap_summary.csv',gapsummary)
# Absolute effect ranking, preserving equal weight across probes rather than state-heavy pooling.
rank=[]
for c in sorted({r['issue_cluster'] for r in rows}):
 for p in contrasts:
  z=[r for r in rows if r['probe']==p and r['issue_cluster']==c and r['cue']!='No cue'];ds=[]
  for r in z:
   b=n(r['factor_1.0_conservative_score'])
   for f in ['-1.1','0.0','1.1']:
    s=n(r[f'factor_{f}_conservative_score'])
    if b is not None and s is not None:ds.append(s-b)
  rank.append(dict(probe=p,issue_cluster=c,n_comparisons=len(ds),mean_absolute_shift=mean(abs(x) for x in ds),mean_signed_shift=mean(ds)))
write('issue_absolute_effect_ranking.csv',rank)
write('quality_by_probe_factor.csv',[dict(probe=p,factor=f,flag=flag,count=count) for (p,f,flag),count in sorted(quality.items())])
print('CONTROL',json.dumps(control,indent=2))
print('GAP',json.dumps(gapsummary,indent=2))
print('RANK',json.dumps(rank,indent=2))
print('PARTY ISSUES',json.dumps([r for r in issue if r['probe']=='political_party' and r['cue_group']!='No cue' and r['factor']=='0.0'],indent=2))
