#!/usr/bin/env python3
"""Regret decomposition analysis on Track F + depth battery logs.

Computes:
  - Stopping regret: best well-seeded (n≥3) fixed depth - adaptive
  - Model regret: coverage hole breakdown (matched - hole, TTT recovery)
  - Per-solve regret from adaptive traj arrays

Outputs:
  - regret_table.csv
  - Console report matching the plan's verification targets
"""

import re
import glob
import json
import sys
from pathlib import Path
from collections import defaultdict


def parse_success_rate(log_path):
    """Extract final success_rate from a log (same regex as scoreboard.py)."""
    try:
        text = Path(log_path).read_text(errors='ignore')
    except Exception:
        return None
    # Try dict-style first (online logs)
    m = re.findall(r"'success_rate':\s*([0-9.]+)", text)
    if m:
        return float(m[-1])
    # Fallback to plain style
    m = re.findall(r'success_rate[^0-9]*([0-9.]+)', text)
    return float(m[-1]) if m else None


def parse_iters_mean(log_path):
    """Mean refinement iterations actually used, per run.

    FIXED 2026-08-27. Two earlier versions were both wrong:
      (1) m[-1] on the log's 'iters mean X/CAP' lines took only the LAST batch
          summary (tworoom_adaCost -> 17.2).
      (2) averaging those lines unweighted is also wrong (-> 22.20 vs 22.48 truth):
          each line is itself a mean over a batch of differing size, so the mean
          of means is not the mean.
    The log simply does not carry enough information to reconstruct the value.
    The authoritative source is the sibling .jsonl, which stores per-episode
    'steps_used'; this is exactly what plots.py uses to build the mean_iters
    column of results.csv. Verified to reproduce results.csv on all arms that
    have a .jsonl. Returns None when no .jsonl exists, rather than silently
    falling back to a wrong log-derived number.
    """
    jf = Path(log_path).with_suffix('.jsonl')
    if not jf.exists():
        return None
    try:
        vals = []
        for line in jf.open():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if 'steps_used' in rec:
                vals.append(float(rec['steps_used']))
    except Exception:
        return None
    return sum(vals) / len(vals) if vals else None


def fixed_depth_curves(logs_dir):
    """Build {env: {depth: [sr, ...]}} from *_fixedN*.log."""
    curves = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(logs_dir / '*_fixed*.log')):
        base = Path(f).stem
        for env in ['tworoom', 'reacher', 'pusht', 'cube']:
            if not base.startswith(env + '_fixed'):
                continue
            tail = base.replace(env + '_fixed', '')
            mm = re.match(r'^(\d+)(_s\d+)?$', tail)
            if not mm:
                continue
            depth = int(mm.group(1))
            sr = parse_success_rate(f)
            if sr is not None:
                curves[env][depth].append(sr)
            break
    return curves


def adaptive_results(logs_dir):
    """Build {(env, tag): {'sr': [float], 'iters': [float]}}."""
    ada = defaultdict(lambda: {'sr': [], 'iters': []})
    for env in ['tworoom', 'reacher', 'pusht', 'cube']:
        for tag in ['adaCost', 'adaEFE']:
            for f in glob.glob(str(logs_dir / f'{env}_{tag}*.log')):
                sr = parse_success_rate(f)
                it = parse_iters_mean(f)
                if sr is not None:
                    ada[(env, tag)]['sr'].append(sr)
                if it is not None:
                    ada[(env, tag)]['iters'].append(it)
    return ada


def v2_cell(logs_dir, model, epoch, arm, beta='b0'):
    """Extract v2 online cell: {sr: [float], n: int}."""
    pat = f'v2_{model}_{epoch}_{arm}_{beta}_s*.log'
    vals = []
    for f in glob.glob(str(logs_dir / pat)):
        sr = parse_success_rate(f)
        if sr is not None:
            vals.append(sr)
    return {'sr': vals, 'n': len(vals), 'mean': sum(vals)/len(vals) if vals else None}


def parse_traj_jsonl(jsonl_path):
    """Parse adaptive traj arrays: list of {env, steps_used, traj: [[e,p,epi],...]}."""
    try:
        lines = Path(jsonl_path).read_text(errors='ignore').strip().split('\n')
    except Exception:
        return []
    rows = []
    for line in lines:
        try:
            obj = json.loads(line)
            if 'traj' in obj and 'steps_used' in obj:
                rows.append(obj)
        except Exception:
            continue
    return rows


def per_solve_regret(logs_dir):
    """Compute per-solve stopping regret from traj arrays.

    For each solve: regret = elite[halt_iter] - min(elite[:]).
    Returns {env: {'regret': [float], 'optimal_iter': [int]}}.
    """
    results = defaultdict(lambda: {'regret': [], 'optimal_iter': []})
    for env in ['tworoom', 'reacher', 'pusht', 'cube']:
        for jf in glob.glob(str(logs_dir / f'{env}_*.jsonl')):
            if 'online' in jf:
                continue
            rows = parse_traj_jsonl(jf)
            for r in rows:
                traj = r.get('traj', [])
                if not traj:
                    continue
                halt = r['steps_used'] - 1
                elites = [t[0] for t in traj]  # first column = elite cost
                best_idx = min(range(len(elites)), key=lambda i: elites[i])
                best_cost = elites[best_idx]
                halt_cost = elites[halt] if halt < len(elites) else elites[-1]
                regret = halt_cost - best_cost
                results[env]['regret'].append(regret)
                results[env]['optimal_iter'].append(best_idx + 1)
    return results


def compute_decomposition(logs_dir):
    """Main decomposition."""
    curves = fixed_depth_curves(logs_dir)
    ada = adaptive_results(logs_dir)

    print("=== STOPPING REGRET ===")
    print(f"{'Env':9} {'Best WS':>18} {'Adaptive':>12} {'Regret':>10}")
    stopping = {}
    for env in ['tworoom', 'reacher', 'pusht', 'cube']:
        if env not in curves:
            continue
        # Best well-seeded (n≥3)
        ws = {d: vals for d, vals in curves[env].items() if len(vals) >= 3}
        if not ws:
            continue
        mean_ws = {d: sum(v)/len(v) for d, v in ws.items()}
        best_d = max(mean_ws, key=lambda d: mean_ws[d])
        best_sr = mean_ws[best_d]
        n = len(ws[best_d])

        # Adaptive
        ada_sr = ada.get((env, 'adaCost'), {}).get('sr', [])
        ada_mean = sum(ada_sr)/len(ada_sr) if ada_sr else None

        if ada_mean is not None:
            regret = best_sr - ada_mean
            stopping[env] = {'best_d': best_d, 'best_sr': best_sr, 'n': n,
                             'ada': ada_mean, 'regret': regret}
            print(f"  {env:7} d{best_d}={best_sr:.1f}(n{n:1})  {ada_mean:10.1f}  {regret:+10.1f}")

    print("\n=== MODEL REGRET (tworoom coverage hole) ===")
    model = {}
    for ep in ['e3rg', 'e5rg']:
        hf = v2_cell(logs_dir, 'twpart', ep, 'fz')
        ho = v2_cell(logs_dir, 'twpart', ep, 'on')
        hs = v2_cell(logs_dir, 'twpart', ep, 'sham')
        mf = v2_cell(logs_dir, 'twrand80', ep, 'fz')
        ff = v2_cell(logs_dir, 'tw100', ep, 'fz')

        if any(c['mean'] is None for c in [hf, ho, hs, mf, ff]):
            continue

        gap = mf['mean'] - hf['mean']
        ttt_gain = ho['mean'] - hf['mean']
        sham_gain = hs['mean'] - hf['mean']
        content = ho['mean'] - hs['mean']
        irred = gap - ttt_gain

        model[ep] = {
            'hole_fz': hf['mean'], 'matched_fz': mf['mean'], 'full_fz': ff['mean'],
            'gap': gap, 'ttt': ttt_gain, 'sham': sham_gain, 'content': content,
            'irred': irred
        }

        print(f"  [{ep}] hole={hf['mean']:.1f}  matched={mf['mean']:.1f}  full={ff['mean']:.1f}")
        print(f"        gap={gap:.1f}  TTT={ttt_gain:+.1f} ({100*ttt_gain/gap:.0f}%)"
              f"  sham={sham_gain:+.1f} ({100*sham_gain/gap:.0f}%)"
              f"  content={content:+.1f}")
        print(f"        irreducible={irred:.1f} ({100*irred/gap:.0f}%)")

    print("\n=== VERIFICATION TARGETS ===")
    # Must match paper's Track F numbers
    if 'e3rg' in model:
        m = model['e3rg']
        print(f"  hole e3 TTT gain: {m['ttt']:.1f}  (paper: +18.8)")
        print(f"  hole e3 sham gain: {m['sham']:.1f}  (paper: +9.2)")

    print("\n=== PER-SOLVE REGRET SUMMARY ===")
    ps = per_solve_regret(logs_dir)
    for env in ['tworoom', 'reacher', 'pusht', 'cube']:
        if env in ps and ps[env]['regret']:
            r = ps[env]['regret']
            o = ps[env]['optimal_iter']
            print(f"  {env:9} n={len(r):4}  mean_regret={sum(r)/len(r):7.2f}"
                  f"  mean_opt_iter={sum(o)/len(o):5.1f}")

    return {'stopping': stopping, 'model': model, 'per_solve': ps}


def write_csv(decomp, out_path):
    """Write regret_table.csv."""
    with open(out_path, 'w') as f:
        f.write("# Stopping regret\n")
        f.write("env,best_depth,best_sr,n,adaptive_sr,stopping_regret\n")
        for env, d in decomp['stopping'].items():
            f.write(f"{env},{d['best_d']},{d['best_sr']:.1f},{d['n']},"
                    f"{d['ada']:.1f},{d['regret']:+.1f}\n")

        f.write("\n# Model regret (tworoom coverage hole)\n")
        f.write("epoch,hole_fz,matched_fz,full_fz,gap,ttt_gain,sham,content,irreducible\n")
        for ep, d in decomp['model'].items():
            f.write(f"{ep},{d['hole_fz']:.1f},{d['matched_fz']:.1f},{d['full_fz']:.1f},"
                    f"{d['gap']:.1f},{d['ttt']:+.1f},{d['sham']:+.1f},{d['content']:+.1f},"
                    f"{d['irred']:.1f}\n")


if __name__ == '__main__':
    logs_dir = Path('/tmp/exp/logs')
    if not logs_dir.exists():
        print(f"Error: {logs_dir} not found. Run the archive pull first.", file=sys.stderr)
        sys.exit(1)

    decomp = compute_decomposition(logs_dir)

    out = Path('/Users/stone/aif-repo/exp/regret_table.csv')
    write_csv(decomp, out)
    print(f"\n✓ Wrote {out}")
