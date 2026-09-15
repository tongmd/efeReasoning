#!/usr/bin/env python3
"""Recompute the full beta grid from immutable episode-level run logs.

Usage: python scripts/audit_beta_grid.py --logs /path/to/grid/logs --out audit
Requires numpy, scipy, matplotlib. Never alters source logs. The historical
SD threshold is retained for comparison, not interpreted as an inferential floor.
"""
import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ENVS = ['tworoom', 'pusht', 'reacher', 'cube']
DOSES = [-50, -20, -10, -3, 0, 3, 10, 50]
LABELS = ['TwoRoom', 'PushT', 'Reacher', 'Cube']
FLOORS = dict(zip(ENVS, [2.88, 3.22, 3.72, 2.10]))
PAT = re.compile(r'^(tworoom|pusht|reacher|cube)_beta(-?\d+)_s(\d+)(?:_rep(\d+))?\.log$')
RESULT = re.compile(r"\{'success_rate': ([0-9.]+), 'episode_successes': array\((\[[^\]]*\])")


def read_run(path):
    hits = RESULT.findall(path.read_text(errors='replace'))
    if len(hits) != 1:
        raise ValueError(f'{path.name}: expected one result, found {len(hits)}')
    sr, text = hits[0]
    eps = ast.literal_eval(text)
    if len(eps) != 50 or any(type(x) is not bool for x in eps):
        raise ValueError(f'{path.name}: expected 50 boolean episode outcomes')
    value = 100 * np.mean(eps)
    if abs(value - float(sr)) > 1e-6:
        raise ValueError(f'{path.name}: success_rate disagrees with episodes')
    return float(value), eps


def paired(a, b):
    d = a - b
    mean = float(d.mean())
    se = float(stats.sem(d))
    half = float(stats.t.ppf(.975, len(d)-1) * se)
    p = float(stats.ttest_1samp(d, 0).pvalue) if se else (0.0 if mean else 1.0)
    # Reset explicitly for each contrast; paired resampling retains seed matching.
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    return dict(delta=mean, sd_diff=float(d.std(ddof=1)),
                t_ci=[mean-half, mean+half], p=p,
                bootstrap_ci=np.quantile(boot, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('audit'))
    parser.add_argument('--figures', type=Path, default=Path('figures'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, rep, manifest, episodes = {}, {}, {}, []
    for path in sorted(args.logs.glob('*.log')):
        m = PAT.fullmatch(path.name)
        if not m:
            continue
        env, dose, seed, r = m.groups()
        dose, seed = int(dose), int(seed)
        if dose not in DOSES or seed not in range(1, 101):
            continue
        sr, eps = read_run(path)
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        key = (env, dose, seed)
        rep.setdefault(key, []).append((path.name, sr))
        if r is None:
            if key in data:
                raise ValueError(f'duplicate base cell {key}')
            data[key] = sr
            episodes.append(dict(env=env, beta=dose, seed=seed, successes=sum(eps),
                                 episodes=len(eps), success=sr, outcomes=''.join(str(int(x)) for x in eps),
                                 source=path.name, sha256=manifest[path.name]))
    expected = {(e, b, s) for e in ENVS for b in DOSES for s in range(1,101)}
    if set(data) != expected:
        raise ValueError(f'grid incomplete; missing={sorted(expected-set(data))}; extra={sorted(set(data)-expected)}')
    arrays = {(e,b):np.array([data[e,b,s] for s in range(1,101)]) for e in ENVS for b in DOSES}
    rows = []
    for e in ENVS:
        for b in DOSES:
            a, base = arrays[e,b], arrays[e,0]
            row = dict(env=e, beta=b, n=100, mean=float(a.mean()), sd=float(a.std(ddof=1)))
            if b:
                row.update(paired(a,base))
                row['historical_gate'] = (row['bootstrap_ci'][0]>0 or row['bootstrap_ci'][1]<0) and abs(row['delta'])>FLOORS[e]
                row['s1_20'] = paired(a[:20],base[:20])
                row['s21_100'] = paired(a[20:],base[20:])
            rows.append(row)
    ordered = sorted([r for r in rows if r['beta']], key=lambda r:r['p'])
    previous = 0.0
    for k,r in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered)-k)*r['p']))
        r['holm_p_28'] = previous
    ratios = {}
    for e in ENVS:
        a,b = arrays[e,0], arrays[e,50]
        rng = np.random.default_rng(0)
        idx = rng.integers(0,100,size=(100000,100))
        boot = a[idx].mean(axis=1)/b[idx].mean(axis=1)
        ratios[e] = dict(ratio=float(a.mean()/b.mean()), ci=np.quantile(boot,[.025,.975]).tolist(),
                         finite_range=[float((a[b>0]/b[b>0]).min()),float((a[b>0]/b[b>0]).max())],
                         zero_denominators=int((b==0).sum()))
    groups=[]
    for key, runs in sorted(rep.items()):
        if len(runs)<2:
            continue
        vals=np.array([x[1] for x in runs]); p=vals.mean()/100
        groups.append(dict(env=key[0], beta=key[1], seed=key[2], runs=runs,
                           sd=float(vals.std(ddof=1)), binomial_sd=float(100*np.sqrt(p*(1-p)/50))))
    payload=dict(base_runs=len(data), episodes=len(data)*50, bootstrap_seed=0,
                 difference_bootstraps=10000, ratio_bootstraps=100000,
                 ci_method='two-sided paired Student t, df=99; percentile paired bootstrap sensitivity',
                 multiplicity='Holm across all 28 two-sided beta contrasts, exploratory audit',
                 rows=rows, collapse=ratios, replicate_groups=groups)
    (args.out/'beta_stats.json').write_text(json.dumps(payload,indent=2)+'\n')
    (args.out/'raw_log_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (args.out/'beta_runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(episodes[0])); w.writeheader(); w.writerows(episodes)
    table=['\\begin{table}[p]','\\centering',
           '\\caption{Audited uniform dose grid: 100 paired seeds and 50 episodes per run. Success is mean $\\pm$ sample s.d.; $\\Delta$ is relative to the same-seed $\\beta=0$ arm. Intervals are unadjusted paired $t$ intervals (99 d.f.). $p_H$ is the exploratory Holm-adjusted two-sided $p$-value across all 28 contrasts.}',
           '\\label{tab:beta_audited}','\\footnotesize','\\begin{tabular}{lrcrcr}',
           '\\toprule Env & $\\beta$ & Success (\\%) & $\\Delta$ (pp) & 95\\% CI (pp) & $p_H$ \\\\', '\\midrule']
    for r in rows:
        name=LABELS[ENVS.index(r['env'])]
        success=f"${r['mean']:.2f}\\pm{r['sd']:.2f}$"
        if not r['beta']:
            table.append(f"{name} & 0 & {success} & --- & --- & --- \\\\")
        else:
            lo,hi=r['t_ci']; pv=r['holm_p_28']; pstr='$<10^{-4}$' if pv<1e-4 else f'{pv:.4f}'
            table.append(f"{name} & {r['beta']:+d} & {success} & ${r['delta']:+.2f}$ & $[{lo:+.2f},{hi:+.2f}]$ & {pstr} \\\\")
    table.extend(['\\bottomrule','\\end{tabular}','\\end{table}'])
    (args.out/'beta_table.tex').write_text('\n'.join(table)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#2878B5','#D55E00','#009E73','#6654A3']
    args.figures.mkdir(parents=True,exist_ok=True)
    def draw_axes(ax):
        for e,label,c in zip(ENVS,LABELS,colors):
            selected=[r for r in rows if r['env']==e]
            means=np.array([r['mean'] for r in selected]); sem=np.array([r['sd']/10 for r in selected])
            ax[0].plot(DOSES,means,'o-',color=c,label=label,ms=3)
            ax[0].fill_between(DOSES,means-sem,means+sem,color=c,alpha=.13)
            rr=[r for r in selected if r['beta']]
            xx=np.array([r['beta'] for r in rr],float)
            # Small offsets in symlog coordinates are unnecessary: use different markers.
            ax[1].errorbar(xx,[r['delta'] for r in rr],yerr=[r['delta']-r['t_ci'][0] for r in rr],fmt='o-',color=c,ms=3,capsize=2,lw=1)
        for a in ax:
            a.set_xscale('symlog',linthresh=3); a.set_xticks(DOSES); a.set_xticklabels([str(b) for b in DOSES],fontsize=7, rotation=35, ha='right')
            a.set_xlabel(r'Disagreement weight $\beta$'); a.grid(alpha=.15); a.spines[['top','right']].set_visible(False)
        ax[0].set_title('(a) Success, mean ± SEM'); ax[0].set_ylabel('Success (%)'); ax[0].set_ylim(0,100)
        ax[0].legend(fontsize=7,loc='lower left',ncol=2,frameon=False)
        ax[1].set_title('(b) Seed-paired difference, 95% CI'); ax[1].set_ylabel('Difference from β=0 (pp)');ax[1].axhline(0,c='gray',lw=.7)
    fig,ax=plt.subplots(1,2,figsize=(7,2.65),layout='constrained');draw_axes(ax)
    for ext in ['pdf','png']:fig.savefig(args.figures/f'dose_response_main.{ext}',dpi=240)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(7,5.6),layout='constrained');draw_axes(ax[0])
    for i,g in enumerate(groups):
        ax[1,0].scatter(i,g['sd'],color=colors[ENVS.index(g['env'])],zorder=3)
        ax[1,0].scatter(i,g['binomial_sd'],marker='x',c='gray')
    ax[1,0].set_xticks(range(len(groups)));ax[1,0].set_xticklabels([f"{g['env'][:2]} {g['beta']:+d}/s{g['seed']}" for g in groups],rotation=40,ha='right',fontsize=7)
    ax[1,0].set_ylabel('Run-level SD (pp)');ax[1,0].set_title('(c) Rerun SD vs. binomial reference')
    for i,e in enumerate(ENVS):
        r=ratios[e];v=r['ratio'];lo,hi=r['ci']
        ax[1,1].errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',c=colors[i],capsize=3)
        ax[1,1].annotate(f'{v:.2f}×',(i,hi),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    ax[1,1].set_xticks(range(4));ax[1,1].set_xticklabels(LABELS,fontsize=8)
    ax[1,1].set_ylim(0,13.5);ax[1,1].set_ylabel('Mean success at β=0 / β=+50');ax[1,1].set_title('(d) Success ratio, bootstrap 95% CI')
    for a in ax[1]:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15)
    for ext in ['pdf','png']:fig.savefig(args.figures/f'dose_response_n100.{ext}',dpi=240)
    plt.close(fig)
    print(json.dumps(dict(base_runs=len(data),episodes=len(data)*50,pusht_collapse=ratios['pusht'],
                         selected=[r for r in rows if r['env']=='reacher' and r['beta'] in [-50,-20,-10]],replicate_groups=groups),indent=2))

if __name__=='__main__':
    main()
