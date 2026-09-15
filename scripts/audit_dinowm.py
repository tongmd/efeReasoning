#!/usr/bin/env python3
"""Rebuild DINO-WM summaries and curves from the recovered cap-30 battery."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('audit'));p.add_argument('--figures',type=Path,default=Path('figures'));a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True);a.figures.mkdir(exist_ok=True,parents=True)
runs=[];curves={}; hashes={}
for f in sorted(a.raw.glob('*/logs.json')):
 env,arm,seed=f.parent.name.split('_');seed=int(seed[1:]);rr=[json.loads(l) for l in f.read_text().splitlines()]
 hashes[str(f.relative_to(a.raw))]=hashlib.sha256(f.read_bytes()).hexdigest()
 ends=[r['final_eval/success_rate'] for r in rr if 'final_eval/success_rate' in r];assert len(ends)==1
 curve={r['step']:r['plan_0/success_rate'] for r in rr if 'plan_0/success_rate' in r};assert set(curve)==set(range(1,31))
 assert abs(curve[30]-ends[0])<1e-9
 halts=[r['plan_0/halt_iters'] for r in rr if 'plan_0/halt_iters' in r]
 costs=[r['plan_0/mean_elite_cost'] for r in rr if 'plan_0/mean_elite_cost' in r]
 assert all(len(c)==50 for c in costs)
 depth=np.mean(halts[0]) if halts else 30
 runs.append(dict(env=env,arm=arm,seed=seed,success=ends[0],depth=float(depth),n_episodes=50,source=str(f.relative_to(a.raw))))
 curves[env,arm,seed]=dict(success=[curve[i] for i in range(1,31)],cost=[np.mean([x for x in c if x is not None]) for c in costs])
summary={}
for env in ['wall','pusht']:
 for arm in sorted({r['arm'] for r in runs if r['env']==env}):
  rs=[r for r in runs if r['env']==env and r['arm']==arm];assert [r['seed'] for r in rs]==[1,2,3,4,5]
  vals=np.array([r['success'] for r in rs]);base=np.array([r['success'] for r in runs if r['env']==env and r['arm']=='fixed30']);d=100*(vals-base)
  h=stats.t.ppf(.975,4)*stats.sem(d)
  summary[f'{env}_{arm}']=dict(mean=float(vals.mean()),sd=float(vals.std(ddof=1)),mean_depth=float(np.mean([r['depth'] for r in rs])),paired_pp=float(d.mean()),paired_ci=[float(d.mean()-h),float(d.mean()+h)])
wall=np.array([curves['wall','fixed30',s]['success'] for s in range(1,6)]);k=int(wall.mean(0).argmax());v=wall[:,k];end=wall[:,-1]
peak=dict(depth=k+1,mean=float(v.mean()),sd=float(v.std(ddof=1)),final=float(end.mean()),relative_decline=float(1-end.mean()/v.mean()),all_seeds_decline=bool(np.all(v>end)),selection='post-hoc maximum of common-depth seed means')
(a.out/'dinowm_stats.json').write_text(json.dumps(dict(runs=runs,summary=summary,wall_peak=peak,raw_sha256=hashes),indent=2)+'\n')
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(7,2.7),layout='constrained');xx=np.arange(1,31)
for j,env in enumerate(['pusht','wall']):
 v=np.array([curves[env,'fixed30',s]['success'] for s in range(1,6)])
 for row in v:ax[j].plot(xx,row,c='.75',lw=.6)
 ax[j].plot(xx,v.mean(0),c='#D55E00',lw=1.8,label='fixed-depth mean')
 for arm,col,marker in [('halt1e-2','#2878B5','*'),('halt3e-3','#6654A3','s')]:
  r=summary[f'{env}_{arm}'];ax[j].plot(r['mean_depth'],r['mean'],marker=marker,c=col,ms=7,label=arm)
 if env=='wall':
  r=summary['wall_ensK5'];ax[j].plot(30,r['mean'],'D',c='#009E73',ms=5,label='fixed K=5')
 ax[j].set_title(('(a) PushT','(b) Wall')[j]);ax[j].set_xlabel('CEM refinement depth');ax[j].set_ylabel('Success fraction');ax[j].set_ylim(0,1)
 ax[j].legend(fontsize=6,loc='lower right',frameon=False)
for env,col in [('pusht','#2878B5'),('wall','#D55E00')]:
 v=np.array([curves[env,'fixed30',s]['cost'] for s in range(1,6)])
 ax[2].plot(xx,(v/v[:,0,None]).mean(0),c=col,label=env)
ax[2].set_title('(c) Model-cost descent');ax[2].set_xlabel('CEM refinement depth');ax[2].set_ylabel('Mean elite cost / initial cost');ax[2].legend(frameon=False,fontsize=7)
for z in ax:z.spines[['top','right']].set_visible(False);z.grid(alpha=.15)
for ext in ['png','pdf']:fig.savefig(a.figures/f'fig12_wall_collapse.{ext}',dpi=250)
print(json.dumps(dict(summary=summary,wall_peak=peak),indent=2))
