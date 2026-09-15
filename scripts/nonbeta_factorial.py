#!/usr/bin/env python3
"""Audit the separate 2x2 factorial and compare its fixed runs with coverage.
No manuscript mutation. Success is recomputed from 50 episode booleans;
sample standard deviations and paired bootstrap intervals are generated.
"""
import argparse,csv,hashlib,json,re
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--factorial-logs',type=Path,required=True)
ap.add_argument('--coverage-logs',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True)
a=ap.parse_args();a.out_dir.mkdir(exist_ok=True,parents=True)
seeds=[42,7,123,5,99];rows=[];cells={}
def parse(p):
    t=p.read_text(errors='replace');sr=re.findall(r"'success_rate':\s*([\d.eE+-]+)",t)
    ea=re.findall(r"'episode_successes':\s*array\((\[[^\]]*\])",t,re.S)
    assert len(sr)==len(ea)==1,p
    eps=re.findall('True|False',ea[0]);v=100*eps.count('True')/len(eps)
    assert len(eps)==50 and abs(v-float(sr[0]))<1e-6,p
    goals=re.findall(r'goal_region filter[^\n]+',t)
    updates=re.findall(r"'n_updates':\s*(\d+)",t)
    return {'name':p.name,'success':v,'episodes':len(eps),'successes':eps.count('True'),
            'episode_bits':''.join('1'if x=='True'else'0' for x in eps),
            'goal_filter':goals[-1] if goals else '', 'n_updates':int(updates[-1]) if updates else None,
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
for p in sorted(a.factorial_logs.glob('regret_twpart_e3rg_*.log')):
    m=re.fullmatch(r'regret_twpart_e3rg_(fz|on)_(cem|ada)_s(\d+)\.log',p.name);assert m,p
    r={'training':m[1],'solver':m[2],'seed':int(m[3]),**parse(p)}
    key=(r['training'],r['solver'],r['seed']);assert key not in cells
    cells[key]=r;rows.append(r)
assert len(cells)==20
def stats(v):
    ar=np.asarray(v,float);rng=np.random.default_rng(20260915)
    boot=ar[rng.integers(0,len(ar),(100000,len(ar)))].mean(1)
    return {'n':len(ar),'mean':float(ar.mean()),'sd_sample':float(ar.std(ddof=1)),
            'ci95':[float(x) for x in np.percentile(boot,[2.5,97.5])],'values':list(v)}
sumrows=[]
for tr in ['fz','on']:
    for sol in ['cem','ada']:
        sumrows.append({'training':tr,'solver':sol,**stats([cells[(tr,sol,s)]['success'] for s in seeds])})
contrasts=[]
for s in seeds:
    fzcem=cells[('fz','cem',s)]['success'];fzada=cells[('fz','ada',s)]['success']
    oncem=cells[('on','cem',s)]['success'];onada=cells[('on','ada',s)]['success']
    contrasts.append({'seed':s,'ttt_fixed':oncem-fzcem,'ttt_adaptive':onada-fzada,
        'ttt_main_effect':((oncem-fzcem)+(onada-fzada))/2,
        'adaptive_main_effect':((fzada-fzcem)+(onada-oncem))/2,
        'interaction':onada-oncem-fzada+fzcem})
effects={k:stats([r[k] for r in contrasts]) for k in contrasts[0] if k!='seed'}
compare=[]
for s in seeds:
    for tr in ['fz','on']:
        cov=parse(a.coverage_logs/f'v2_twpart_e3rg_{tr}_b0_s{s}.log');fac=cells[(tr,'cem',s)]
        compare.append({'seed':s,'training':tr,'coverage_name':cov['name'],'factorial_name':fac['name'],
            'coverage_success':cov['success'],'factorial_success':fac['success'],
            'same_episode_bits':cov['episode_bits']==fac['episode_bits'],'same_goal_filter':cov['goal_filter']==fac['goal_filter'],
            'coverage_n_updates':cov['n_updates'],'factorial_n_updates':fac['n_updates'],
            'coverage_sha256':cov['sha256'],'factorial_sha256':fac['sha256']})
def writecsv(name,rs):
    with (a.out_dir/name).open('w') as f:
        w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
writecsv('nonbeta_factorial_inputs.csv',rows);writecsv('nonbeta_factorial_groups.csv',sumrows)
writecsv('nonbeta_factorial_pairs.csv',contrasts);writecsv('nonbeta_factorial_coverage_comparison.csv',compare)
report={'scope':'Separate archived e3 TwoRoom factorial; do not substitute it for the coverage table.',
        'seed_order':seeds,'cell_count':20,'episode_validation':'20/20 files, exactly 50 booleans, agreement with logged success',
        'sd':'sample, ddof=1','bootstrap':{'seed':20260915,'resamples':100000,'unit':'paired evaluation seed'},
        'groups':sumrows,'effects':effects,
        'provenance_limit':'The two run sets share the logged goal filter but are distinct files and online outcomes. Matching names does not verify exact checkpoint hashes, software, or RNG states; the observed difference is not proof of a changed protocol.'}
(a.out_dir/'nonbeta_factorial_statistics.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
