#!/usr/bin/env python3
"""Recompute five manuscript tables from raw controller/online/TD logs.

Example:
  python scripts/nonbeta_tables.py --lewm-logs RAW/qz2_v2_logs \
    --td-logs RAW/tdmpc2_kiti_logs30 --out-dir audit \
    --manuscript main.tex --write

No prior analysis package or summary is imported. Sample SD uses ddof=1.
TD uses only complete seeds 2,3,4,5, beta=0, 30 episodes, fixed 3/6/9/12
and halt epsilon .003. Calibration files are excluded. Input hashes and
per-seed estimates are emitted so that table values have an audit trail.
"""
import argparse, csv, hashlib, json, re
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(v):
    a=np.asarray(v,float)
    return {'n':len(a),'mean':float(a.mean()),'sd_sample':float(a.std(ddof=1)) if len(a)>1 else None}
def ci(v):
    a=np.asarray(v,float);rng=np.random.default_rng(20260915)
    return [float(x) for x in np.percentile(a[rng.integers(0,len(a),(100000,len(a)))].mean(axis=1),[2.5,97.5])]
def csvout(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def replace_table(tex,label,new):
    at=tex.index(r'\label{'+label+'}')
    start=tex.rfind(r'\begin{table}',0,at)
    end=tex.index(r'\end{table}',at)+len(r'\end{table}')
    assert start>=0
    return tex[:start]+new+tex[end:]

ap=argparse.ArgumentParser();ap.add_argument('--lewm-logs',type=Path,required=True)
ap.add_argument('--td-logs',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True)
ap.add_argument('--manuscript',type=Path);ap.add_argument('--write',action='store_true');args=ap.parse_args()
args.out_dir.mkdir(parents=True,exist_ok=True)
groups={};inputrows=[];grouprows=[]
def get(group):
    if group in groups:return groups[group]
    paths=sorted([p for p in args.lewm_logs.glob(group+'*.log') if p.stem==group or re.fullmatch(re.escape(group)+r'_s\d+',p.stem)])
    assert paths,group
    rows=[]
    for p in paths:
        t=p.read_text(errors='replace')
        sr=re.findall(r"'success_rate':\s*([\d.eE+-]+)",t)
        ea=re.findall(r"'episode_successes':\s*array\((\[[^\]]*\])",t,re.S)
        assert len(sr)==1 and len(ea)==1,p
        ep=re.findall('True|False',ea[0]);v=100*ep.count('True')/len(ep)
        assert len(ep)==50 and abs(v-float(sr[0]))<1e-6,p
        ss=re.search(r'_s(\d+)$',p.stem);seed=int(ss.group(1)) if ss else 42
        row={'battery':'lewm','name':p.name,'group':group,'seed':seed,'episodes':50,'success':v,'sha256':sha(p)}
        jp=p.with_suffix('.jsonl');depth=None
        if jp.exists():
            j=[json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
            calls=[x['steps_used'] for x in j if 'steps_used'in x]
            if calls:depth=float(np.mean(calls));row.update(depth=depth,planner_calls=len(calls),depth_sha256=sha(jp))
        rows.append(row);inputrows.append(row)
    assert len(set(r['seed'] for r in rows))==len(rows),group
    out={**summary([r['success'] for r in rows]),'seeds':[r['seed'] for r in rows],'rows':rows}
    if all('depth'in r for r in rows):out['depth']=float(np.mean([r['depth'] for r in rows]))
    groups[group]=out;grouprows.append({'group':group,**{k:v for k,v in out.items() if k!='rows'}})
    return out

def fmt(g,depth=False):
    x=get(g);s=f"${x['mean']:.1f}"
    if x['sd_sample'] is not None:s+=rf"\pm{x['sd_sample']:.1f}"
    s+='$'
    if depth:s+=f" @ ${x['depth']:.1f}$"
    return s
envs=['tworoom','pusht','cube','reacher'];labels=['TwoRoom','PushT','Cube','Reacher']
fixed={'tworoom':30,'pusht':30,'cube':10,'reacher':30}

controller=r'''\begin{table}[t]
\centering
\caption{Success (\%, mean $\pm$ sample s.d., denominator $R-1$) and mean refinement depth; 50 episodes per seed. Seed counts (fixed, primary, best-elite) are TwoRoom $(3,5,3)$, PushT $(5,5,3)$, and Cube/Reacher $(3,3,3)$. The fixed depth is selected from the evaluated grid. Unequal seed sets make these marginal means descriptive; exact sets are in Appendix Table~\ref{tab:stopping}.}
\label{tab:controller_main}
\small
\begin{tabular}{lccc}
\toprule
Environment & Best fixed & Primary & Best-elite \\
 & success @ depth & success @ depth & success @ depth \\
\midrule
'''
for e,l in zip(envs,labels):
    controller+=l+' & '+fmt(e+'_fixed'+str(fixed[e]))+' @ $'+str(fixed[e])+'$ & '+fmt(e+'_adaCost',True)+' & '+fmt(e+'_hb_best_e1e-2',True)+r' \\'+'\n'
controller+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'+r'\end{table}'

stopping=r'''\begin{table}[h]
\centering
\caption{\textbf{Stopping-rule battery.} Success (\%, mean $\pm$ sample s.d., denominator $R-1$) @ mean depth; 50 episodes per seed, cap 30. Primary seeds are $\{42,1,2,3,4\}$ on TwoRoom/PushT and $\{42,1,2\}$ on Cube/Reacher. Fixed-reference seeds are $\{1,2,3\}$ on TwoRoom, $\{42,1,2,3,4\}$ on PushT, and $\{42,1,2\}$ on Cube/Reacher. Best-elite, variance, and mean-change each use $\{42,1,2\}$; shared thresholds are $10^{-2}$, $3\times10^{-2}$, and $10^{-1}$. No-EMA uses $\{42,1,2\}$ on TwoRoom. Epistemic-aware uses $\{42,1,2,3\}$ on Reacher and seed 42 elsewhere. Elite-stability is single-seed. Thus some rows use different seed sets and their mean differences are not fully paired effects; ``---'' denotes an unrun cell.}
\label{tab:stopping}
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Halting signal & TwoRoom & PushT & Cube & Reacher \\
\midrule
'''
for label,suffix in [(r'$\deltaefe$ EMA-mean (primary)','adaCost'),('epistemic-aware (adaEFE)','adaEFE'),('best-elite cost stall','hb_best_e1e-2'),('elite-variance stall','hb_var_e3e-2'),('mean-change stall','hb_mch_e1e-1')]:
    stopping+=label+' & '+' & '.join(fmt(e+'_'+suffix,True) for e in envs)+r' \\'+'\n'
    if suffix=='adaCost':stopping+='no-EMA (v1) & '+fmt('tworoom_adaCostE10',True)+r' & --- & --- & --- \\'+'\n'
stopping+=r'elite-stability (fixed radius) & \multicolumn{4}{c}{depth $30.0$ at thresholds $\{0.6,0.8,0.9\}$ (seed 42)} \\'+'\n'
for e in envs:
    for t in ['06','08','09']:assert get(e+'_hb_eli_t'+t)['depth']==30.0
stopping+=r'elite-stability (self-cal.\ $t=1.0$) & '+' & '.join(fmt(e+'_hb_esc_t10',True) for e in envs)+r' \\'+'\n'+r'\midrule'+'\n'
stopping+='best fixed depth & '+' & '.join(fmt(e+'_fixed'+str(fixed[e]))+f' ($N={fixed[e]}$)' for e in envs)+r' \\'+'\n'
stopping+=r'''\bottomrule
\end{tabular}%
}
\end{table}'''

cols=['v2_twpart_e3rg','v2_twpart_e5rg','v2_twrand80_e2rg','v2_tw100_e2rg','v2_anchor_rg']
def covdiff(c,a,b):return get(c+'_'+a+'_b0')['mean']-get(c+'_'+b+'_b0')['mean']
def diffcells(a,b):return ' & '.join(f'${covdiff(c,a,b):+.1f}$' if not(c=='v2_anchor_rg' and b=='sham') else '---' for c in cols)
recovery=[]
for c,ref in [('v2_twpart_e3rg','v2_twrand80_e3rg'),('v2_twpart_e5rg','v2_twrand80_e5rg')]:
    baseline=get(c+'_fz_b0')['mean'];reference=get(ref+'_fz_b0')['mean']
    recovery.append({'hole':c,'reference':ref,'frozen_mean':baseline,'reference_frozen_mean':reference,
                     'gain':covdiff(c,'on','fz'),'recovered_pct':100*covdiff(c,'on','fz')/(reference-baseline)})
cov=[]
for arm in ['fz','on','sham']:
    cov.append([fmt(c+'_'+arm+'_b0') if not(c=='v2_anchor_rg' and arm=='sham') else '---' for c in cols])
adapt=r'''\begin{table}[t]
\centering
\caption{Coverage intervention, recovered sample \#2 battery. Success (\%, mean $\pm$ sample s.d., denominator $R-1$); 50 episodes per seed. The first four columns use $\{42,7,123,5,99\}$ ($R=5$); the released anchor uses $\{42,7,123\}$ ($R=3$). Frozen, online, and sham arms share each column's seed set. ``Matched'' is the random-drop e2 checkpoint matched on frozen success. Deficit recovery instead uses the random-drop e3/e5 references (87.2\%/83.2\%).}
\label{tab:adaptation_main}
\small
\begin{tabular}{lccccc}
\toprule
Arm & Hole e3 & Hole e5 & Matched & Full e2 & Released \\
$R$ & 5 & 5 & 5 & 5 & 3 \\
\midrule
'''
for name,v in zip(['Frozen','Online','Sham'],cov):adapt+=name+' & '+' & '.join(v)+r' \\'+'\n'
adapt+=r'Online $-$ sham (pp) & '+diffcells('on','sham')+r' \\'+'\n'
adapt+='Deficit recovered & '+' & '.join(f"${r['recovered_pct']:.1f}\\%$" for r in recovery)+r' & --- & --- & --- \\'+'\n'
adapt+=r'''\bottomrule
\end{tabular}
\end{table}'''
online=r'''\begin{table}[h]
\centering
\small
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{2}{c}{hole (corner removed)} & matched & full & released \\
 & e3 & e5 & (fz-matched, e2) & (e2) & anchor \\
$R$ & 5 & 5 & 5 & 5 & 3 \\
\midrule
'''
for name,v in zip(['frozen','online','sham updates'],cov):online+=name+' & '+' & '.join(v)+r' \\'+'\n'
online+=r'\midrule'+'\n'+r'online $-$ frozen (pp) & '+diffcells('on','fz')+r' \\'+'\n'
online+=r'online $-$ sham (pp) & '+diffcells('on','sham')+r' \\'+'\n'
online+=r'''\bottomrule
\end{tabular}
\caption{\textbf{Coverage-intervention sample \#2.} Success (\%, mean $\pm$ sample s.d., denominator $R-1$), 50 episodes per seed. The first four columns use seeds $\{42,7,123,5,99\}$; the released anchor uses $\{42,7,123\}$. Differences pair seeds within each column. The matched checkpoint is random-drop e2, chosen to match the hole e3 frozen success. The volume-matched e3/e5 frozen references used for deficit recovery are separate cells, with success 87.2\%/83.2\%. This table does not pool the independently reported first sample or the separate factorial reruns.}
\label{tab:online}
\end{table}'''

td={};tdinputs=[]
for p in sorted(args.td_logs.glob('*.jsonl')):
    if p.name.startswith('td_calib'):continue
    js=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if len(js)!=1:continue
    j=js[0]
    if j.get('episodes')!=30 or j.get('seed') not in [2,3,4,5] or j.get('beta')!=0:continue
    if j['mode'] not in ['fixed-3','fixed-6','fixed-9','fixed-12','halt-eps0.003']:continue
    key=(j['task'],j['mode'],j['seed']);assert key not in td,key
    hist=j['halt_iters_hist'];assert sum(hist.values())==j['plan_calls']
    assert abs(sum(int(k)*v for k,v in hist.items())/sum(hist.values())-j['iterations_mean'])<1e-6
    td[key]=j;tdinputs.append({'battery':'tdmpc2','name':p.name,'sha256':sha(p),**{k:j[k] for k in ['task','mode','seed','episodes','return_mean','iterations_mean','checkpoint','max_iterations']}})
tasks=sorted(set(k[0] for k in td));assert len(tasks)==19
tdrows=[]
for task in tasks:
    vals={m:np.array([td[(task,m,s)]['return_mean'] for s in [2,3,4,5]]) for m in ['fixed-3','fixed-6','fixed-9','fixed-12','halt-eps0.003']}
    best=max(['fixed-3','fixed-6','fixed-9','fixed-12'],key=lambda m:vals[m].mean())
    f=vals[best];h=vals['halt-eps0.003'];delta=h-f
    d=[td[(task,'halt-eps0.003',s)]['iterations_mean'] for s in [2,3,4,5]]
    row={'task':task,'best_fixed_depth':int(best.split('-')[1]),'n_seeds':4,'episodes_per_seed':30,
         'fixed_mean':float(f.mean()),'fixed_sd_sample':float(f.std(ddof=1)),
         'halt_mean':float(h.mean()),'halt_sd_sample':float(h.std(ddof=1)),
         'retained_pct':float(100*h.mean()/f.mean()),'halt_depth':float(np.mean(d)),
         'paired_delta_mean':float(delta.mean()),'paired_delta_sd_sample':float(delta.std(ddof=1)),
         'paired_delta_ci95':ci(delta)}
    tdrows.append(row)
tdsummary={'n_tasks':19,'seeds':[2,3,4,5],'episodes_per_seed':30,'mean_retained_pct':float(np.mean([r['retained_pct'] for r in tdrows])),
           'worst_retained_pct':min(r['retained_pct'] for r in tdrows),'mean_halt_depth':float(np.mean([r['halt_depth'] for r in tdrows]))}
tdtable=r'''\begin{table}[h]
\centering
\caption{\textbf{TD-MPC2 transfer: recovered replication battery.} Nineteen DMControl tasks, four evaluation seeds $\{2,3,4,5\}$ and 30 episodes per seed (120 episodes per task and configuration), one released checkpoint per task. Returns are mean $\pm$ sample s.d. across seeds (denominator $R-1$). The fixed reference maximizes the mean over $N\in\{3,6,9,12\}$ on these same seeds; halting uses $\varepsilon=3\times10^{-3}$ and cap 8. Retained return is the ratio of the two means, and depth is averaged over seeds. Calibration runs are excluded. Summary rows average tasks equally; the fixed-depth selection is descriptive, not a separate held-out tuning comparison.}
\label{app:tdmpc2}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrcccc}
\toprule
Task & $N^*$ & Fixed return & Halt return & Retained & Depth \\
\midrule
'''
for r in tdrows:
    tdtable+=f"{r['task']} & {r['best_fixed_depth']} & ${r['fixed_mean']:.1f}\\pm{r['fixed_sd_sample']:.1f}$ & ${r['halt_mean']:.1f}\\pm{r['halt_sd_sample']:.1f}$ & ${r['retained_pct']:.1f}\\%$ & ${r['halt_depth']:.1f}$"+r' \\'+'\n'
tdtable+=r'\midrule'+'\n'+r'\multicolumn{4}{l}{Mean over 19 tasks} & $'+f"{tdsummary['mean_retained_pct']:.1f}"+r'\%$ & $'+f"{tdsummary['mean_halt_depth']:.1f}"+r'$ \\'+'\n'
tdtable+=r'\multicolumn{4}{l}{Worst retained return} & $'+f"{tdsummary['worst_retained_pct']:.1f}"+r'\%$ & --- \\'+'\n'+r'''\bottomrule
\end{tabular}
\end{table}'''

# Exact paired coverage differences and controller contrasts are separately
# available; marginal table means are never silently treated as fully paired.
pairs=[]
def pair(name,a,b):
    ar={r['seed']:r['success'] for r in get(a)['rows']};br={r['seed']:r['success'] for r in get(b)['rows']}
    ss=sorted(ar.keys()&br.keys());d=[ar[s]-br[s] for s in ss]
    pairs.append({'contrast':name,'a':a,'b':b,'seeds':ss,**summary(d),'ci95':ci(d),'individual_differences':d})
for e in envs:pair(e+' primary minus fixed',e+'_adaCost',e+'_fixed'+str(fixed[e]))
for c in cols:
    pair(c+' online minus frozen',c+'_on_b0',c+'_fz_b0')
    if c!='v2_anchor_rg':pair(c+' online minus sham',c+'_on_b0',c+'_sham_b0')
for c,ref in [('v2_twpart_e3rg','v2_twrand80_e3rg'),('v2_twpart_e5rg','v2_twrand80_e5rg')]:
    get(ref+'_fz_b0')

csvout(args.out_dir/'nonbeta_inputs.csv',inputrows+tdinputs)
csvout(args.out_dir/'nonbeta_groups.csv',grouprows)
csvout(args.out_dir/'nonbeta_td_transfer.csv',tdrows)
csvout(args.out_dir/'nonbeta_paired_contrasts.csv',pairs)
(args.out_dir/'nonbeta_statistics.json').write_text(json.dumps({'sd_convention':'sample, ddof=1','default_unsuffixed_lewm_seed':42,
    'seed_note':'Unsuffixed LeWM logs use the release default seed 42; suffixed names carry the evaluation seed.',
    'bootstrap':{'resamples':100000,'seed':20260915,'method':'paired percentile bootstrap over evaluation seeds'},
    'td_summary':tdsummary,'td_per_task':tdrows,'lewm_groups':grouprows,'paired_contrasts':pairs,'coverage_recovery':recovery},indent=2)+'\n')
tables={'tab:controller_main':controller,'tab:stopping':stopping,'tab:adaptation_main':adapt,'tab:online':online,'app:tdmpc2':tdtable}
for label,table in tables.items():(args.out_dir/('nonbeta_table_'+label.replace(':','_')+'.tex')).write_text(table+'\n')
if args.write:
    assert args.manuscript,'--write requires --manuscript'
    tex=args.manuscript.read_text()
    for label,table in tables.items():tex=replace_table(tex,label,table)
    args.manuscript.write_text(tex)
print(json.dumps(tdsummary,indent=2));print('Updated five tables' if args.write else 'Wrote table/statistic artifacts only')
