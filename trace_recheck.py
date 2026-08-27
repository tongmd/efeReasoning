#!/usr/bin/env python3
"""Re-derive the paper's headline numbers directly from the backup logs.

Parsing conventions reused verbatim from exp/regret_decomp.py
(parse_success_rate / parse_iters_mean regexes).
"""
import re, glob, json, statistics as st
from pathlib import Path
from collections import defaultdict

B = Path('/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aif-v2-backup-20260716')
L = B / 'exp' / 'logs'


def parse_success_rate(log_path):
    """Same regex as regret_decomp.py / scoreboard.py."""
    try:
        text = Path(log_path).read_text(errors='ignore')
    except Exception:
        return None
    m = re.findall(r"'success_rate':\s*([0-9.]+)", text)
    if m:
        return float(m[-1])
    m = re.findall(r'success_rate[^0-9]*([0-9.]+)', text)
    return float(m[-1]) if m else None


def parse_iters_mean(log_path):
    """regret_decomp.py's regex. NOTE: each log prints TWO 'iters mean' lines
    (one per CEM solve per episode); m[-1] therefore returns only the SECOND
    solve, not the run aggregate. Kept verbatim for comparison; the authoritative
    aggregate is the pooled jsonl mean, which equals results.csv exactly."""
    try:
        text = Path(log_path).read_text(errors='ignore')
    except Exception:
        return None
    m = re.findall(r'iters mean[^0-9]*([0-9.]+)', text)
    return float(m[-1]) if m else None


def parse_cap(log_path):
    """The cap IS echoed in the log: 'iters mean 9.8/30 (min 4, max 30)'."""
    try:
        text = Path(log_path).read_text(errors='ignore')
    except Exception:
        return None
    caps = set(re.findall(r'iters mean\s*[0-9.]+\s*/\s*(\d+)', text))
    if len(caps) == 1:
        return int(caps.pop())
    return None if not caps else sorted(int(c) for c in caps)


def ms(vals):
    """mean, sd(ddof=1), n -- sd None when n<2."""
    if not vals:
        return (None, None, 0)
    m = sum(vals) / len(vals)
    s = st.stdev(vals) if len(vals) > 1 else None
    return (m, s, len(vals))


def fmt(vals):
    m, s, n = ms(vals)
    if m is None:
        return "NO DATA"
    sd = f"{s:.2f}" if s is not None else "n/a"
    return f"mean={m:.3f} sd={sd} n={n} vals={sorted(vals)}"


OUT = []
def p(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    OUT.append(line)


# ---------------------------------------------------------------- inventory
def legacy_arms(env):
    """{config: {seed_label: (path, sr)}} for env_*.log."""
    arms = defaultdict(dict)
    for f in sorted(glob.glob(str(L / f'{env}_*.log'))):
        base = Path(f).stem
        tail = base[len(env) + 1:]
        m = re.match(r'^(.*?)(?:_s(\d+))?$', tail)
        cfg, seed = m.group(1), (m.group(2) or 'bare')
        arms[cfg][seed] = (f, parse_success_rate(f))
    return arms


ENVS = ['tworoom', 'pusht', 'reacher', 'cube']
INV = {e: legacy_arms(e) for e in ENVS}


def arm_vals(env, cfg):
    d = INV[env].get(cfg, {})
    return [sr for (_, sr) in d.values() if sr is not None]


def arm_files(env, cfg):
    return sorted(pth for (pth, _) in INV[env].get(cfg, {}).values())


# =========================================================== CLAIM (a)
p("=" * 78)
p("CLAIM (a) PushT +beta dose-response; paper: worst +beta vs beta=0 ~= 15x drop")
p("=" * 78)
p("beta=0 reference: pusht_fixed30 (grid_env.sh runs evaluator.beta=0 solver=cem")
p("                  solver.n_steps=30; cem.yaml default n_steps=30)")
p("")
ladder = []
for cfg in sorted(INV['pusht'].keys()):
    if not re.match(r'^beta-?\d+$', cfg):
        continue
    beta = int(cfg.replace('beta', ''))
    ladder.append((beta, cfg))
ladder.sort()

b0 = arm_vals('pusht', 'fixed30')
p(f"  beta=  0  (pusht_fixed30)   {fmt(b0)}")
for beta, cfg in ladder:
    p(f"  beta={beta:+4d}  (pusht_{cfg})  {fmt(arm_vals('pusht', cfg))}")
p("")
p("  files for beta=0 arm: " + ", ".join(arm_files('pusht', 'fixed30')))
for beta, cfg in ladder:
    p(f"  files pusht_{cfg}: " + ", ".join(arm_files('pusht', cfg)))
p("")
m0, s0, n0 = ms(b0)
worst_beta, worst_cfg, worst_val = None, None, None
for beta, cfg in ladder:
    if beta <= 0:
        continue
    mm, _, _ = ms(arm_vals('pusht', cfg))
    if mm is not None and (worst_val is None or mm < worst_val):
        worst_beta, worst_cfg, worst_val = beta, cfg, mm
if m0 and worst_val:
    p(f"  worst +beta cell = beta={worst_beta:+d} ({worst_cfg}) mean={worst_val:.3f}")
    p(f"  beta=0 mean={m0:.3f}  ->  ratio = {m0/worst_val:.3f}x   (paper: ~15x)")
    p(f"  absolute drop = {m0 - worst_val:.3f} points")


# =========================================================== CLAIM (b)
p("")
p("=" * 78)
p("CLAIM (b) delta-EFE halting compute saving vs the cap; paper: 6-27% per env")
p("=" * 78)
p("cap: cem_adaptive.yaml n_steps=30 (min_steps=3), AND the cap is echoed by each")
p("log itself: 'AdaptiveCEM[best] solve 88.23s | iters mean 9.8/30 (min 4, max 30)'.")
p("So the denominator IS logged per run, not merely assumed. Cap read per-arm below.")
p("")

# check whether any queue line overrides n_steps for an adaptive arm
qover = []
for qf in sorted(glob.glob(str(B / 'exp' / 'q*.txt'))):
    for ln in Path(qf).read_text(errors='ignore').splitlines():
        if 'n_steps' in ln:
            qover.append(f"{Path(qf).name}: {ln.strip()}")
p(f"  queue lines overriding solver.n_steps: {len(qover)}")
for x in qover[:10]:
    p("    " + x)
p("")

rows = []
for env in ENVS:
    for jf in sorted(glob.glob(str(L / f'{env}_*.jsonl'))):
        if 'online' in jf:
            continue
        steps = []
        for ln in Path(jf).read_text(errors='ignore').splitlines():
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if 'steps_used' in o:
                steps.append(o['steps_used'])
        if not steps:
            continue
        base = Path(jf).stem
        cfg = base[len(env) + 1:]
        cfg_noseed = re.sub(r'_s\d+$', '', cfg)
        sr = None
        lg = L / (base + '.log')
        if lg.exists():
            sr = parse_success_rate(lg)
        itm = parse_iters_mean(lg) if lg.exists() else None
        mu = sum(steps) / len(steps)
        cap = parse_cap(lg) if lg.exists() else None
        rows.append(dict(env=env, cfg=cfg, cfg_noseed=cfg_noseed, n_ep=len(steps),
                         mean=mu, mn=min(steps), mx=max(steps), sr=sr,
                         log_iters_mean=itm, cap=cap, jf=jf))

p(f"  adaptive/halting arms with per-episode steps_used: {len(rows)}")
p("")
p(f"  {'env':8} {'config':24} {'n_ep':>5} {'mean_it':>8} {'cap':>4} {'min':>4} "
  f"{'max':>4} {'%saved':>7} {'succ':>6}")
for r in sorted(rows, key=lambda r: (r['env'], r['cfg'])):
    cap = r['cap'] if isinstance(r['cap'], int) else None
    r['saved'] = ((cap - r['mean']) / cap * 100) if cap else None
    sv = f"{r['saved']:7.2f}" if r['saved'] is not None else "  CAP?  "
    sr = f"{r['sr']:.1f}" if r['sr'] is not None else "-"
    p(f"  {r['env']:8} {r['cfg']:24} {r['n_ep']:5d} {r['mean']:8.4f} "
      f"{str(cap):>4} {r['mn']:4d} {r['mx']:4d} {sv} {sr:>6}")

p("")
p("  distinct logged caps across these arms: "
  + str(sorted({r['cap'] for r in rows if isinstance(r['cap'], int)})))
oddcap = [r for r in rows if not isinstance(r['cap'], int)]
p(f"  arms whose cap could not be read from the log: {len(oddcap)}")
for r in oddcap:
    p(f"    {r['env']}_{r['cfg']} cap_parse={r['cap']}")
cap50 = [r for r in rows if r['cap'] == 50]
p(f"  arms running at cap 50 (NOT 30): {len(cap50)} -> "
  + ", ".join(f"{r['env']}_{r['cfg']}" for r in cap50))

# parser cross-check: jsonl recomputation vs the log's own "iters mean"
p("")
mism = [r for r in rows if r['log_iters_mean'] is not None
        and abs(r['log_iters_mean'] - r['mean']) > 1e-3]
p(f"  PARSER NOTE: regret_decomp.py's parse_iters_mean takes m[-1], but every log")
p(f"  prints TWO 'iters mean' lines (2 CEM solves per episode), so it returns only")
p(f"  the SECOND solve. It disagrees with the pooled-jsonl aggregate on {len(mism)} of "
  f"{len([r for r in rows if r['log_iters_mean'] is not None])} arms.")
p(f"  The pooled jsonl mean is authoritative: it reproduces results.csv mean_iters")
p(f"  EXACTLY on all 122 populated rows (verified separately, 0 mismatches).")
for r in mism[:6]:
    p(f"    {r['env']}_{r['cfg']}: log_m[-1]={r['log_iters_mean']} pooled_jsonl={r['mean']:.4f}")

# per-env envelope over halting arms
p("")
p("  PER-ENV envelope of %saved over ALL arms above:")
for env in ENVS:
    rr = [r for r in rows if r['env'] == env and r['saved'] is not None]
    if not rr:
        continue
    sv = [r['saved'] for r in rr]
    best = max(rr, key=lambda r: r['saved'])
    p(f"    {env:8} n_arms={len(rr):3d}  %saved range = {min(sv):6.2f} .. {max(sv):6.2f}"
      f"   (deepest-saving arm: {best['cfg']} mean_it={best['mean']:.3f})")

# ---- the two families the paper's headline could plausibly mean
p("")
p("  The 6-27% window matches NEITHER the full envelope nor a single named family.")
p("  Candidate readings, each computed per-env over its OWN cap:")
for fam, pat in [('adaCost (grid_env.sh default halting)', r'^adaCost$'),
                 ('adaCost, all seeds', r'^adaCost(_s\d+)?$'),
                 ('adaEFE, all seeds', r'^adaEFE(_s\d+)?$'),
                 ('adaCost+adaEFE, all seeds', r'^ada(Cost|EFE)(_s\d+)?$')]:
    p(f"    -- family: {fam}")
    allsv = []
    for env in ENVS:
        rr = [r for r in rows if r['env'] == env and re.match(pat, r['cfg'])
              and r['saved'] is not None]
        if not rr:
            p(f"       {env:8} no arms")
            continue
        sv = [r['saved'] for r in rr]
        allsv += sv
        mu = sum(r['mean'] for r in rr) / len(rr)
        p(f"       {env:8} n={len(rr):2d} mean_used={mu:6.3f}/cap{rr[0]['cap']} "
          f"%saved {min(sv):6.2f}..{max(sv):6.2f} (mean {sum(sv)/len(sv):6.2f})")
    if allsv:
        p(f"       ALL-ENV envelope: {min(allsv):.2f}% .. {max(allsv):.2f}%")

p("")
inwin = [r for r in rows if r['saved'] is not None and 6.0 <= r['saved'] <= 27.0]
p(f"  arms whose %saved lies inside the paper's 6-27% window: {len(inwin)} of "
  f"{len([r for r in rows if r['saved'] is not None])}")
never = [r for r in rows if r['saved'] is not None and r['saved'] <= 0.0]
p(f"  arms that NEVER halted early (%saved <= 0): {len(never)}")
for r in never:
    p(f"    {r['env']}_{r['cfg']} mean_it={r['mean']:.4f} cap={r['cap']} "
      f"%saved={r['saved']:.2f} succ={r['sr']}")


# =========================================================== CLAIM (c)
p("")
p("=" * 78)
p("CLAIM (c) reacher beta<0 gain; paper: +12.5% relative, ~6x smaller seed sd")
p("=" * 78)
r0 = arm_vals('reacher', 'fixed30')
rn10 = arm_vals('reacher', 'beta-10')
p(f"  beta= 0  (reacher_fixed30)  {fmt(r0)}")
p(f"  beta=-10 (reacher_beta-10)  {fmt(rn10)}")
p("  files beta=0 : " + ", ".join(arm_files('reacher', 'fixed30')))
p("  files beta=-10: " + ", ".join(arm_files('reacher', 'beta-10')))
p("")
p("  full reacher beta ladder + fixed-depth curve:")
for cfg in sorted(INV['reacher'].keys()):
    if re.match(r'^(beta-?\d+|fixed\d+)$', cfg):
        p(f"    reacher_{cfg:12} {fmt(arm_vals('reacher', cfg))}")
p("")
m0r, s0r, n0r = ms(r0)
mnr, snr, nnr = ms(rn10)
if m0r and mnr:
    p(f"  relative gain = ({mnr:.3f} - {m0r:.3f}) / {m0r:.3f} = "
      f"{(mnr - m0r) / m0r * 100:.3f}%   (paper: 12.5%)")
    if snr and s0r:
        p(f"  sd ratio = {s0r:.4f} / {snr:.4f} = {s0r / snr:.3f}x   (paper: ~6x)")
    p(f"  range ratio = {max(r0)-min(r0):.1f} / {max(rn10)-min(rn10):.1f} = "
      f"{(max(r0)-min(r0))/(max(rn10)-min(rn10)):.3f}x")
    p(f"  n seeds: beta=0 n={n0r}, beta=-10 n={nnr}  (unbalanced)")


# =========================================================== CLAIM (d)
p("")
p("=" * 78)
p("CLAIM (d) model-quality ladder: probe error + beta=0 vs beta=-10 per rung")
p("=" * 78)

probes = {}
for pf in sorted(glob.glob(str(L / 'probe_v2_*.json'))):
    txt = Path(pf).read_text(errors='ignore').strip().splitlines()
    payload = None
    for ln in reversed(txt):
        try:
            o = json.loads(ln)
            if isinstance(o, dict) and 'onestep_mse' in o:
                payload = o
                break
        except Exception:
            continue
    if payload:
        probes[Path(pf).stem.replace('probe_v2_', '')] = payload

p("  per-checkpoint probe error (exp/logs/probe_v2_*.json):")
p(f"    {'rung':14} {'onestep_mse':>12} {'rollout_mse':>12} {'n_clips':>8}")
for k in sorted(probes):
    d = probes[k]
    p(f"    {k:14} {d.get('onestep_mse'):12.6f} {d.get('rollout_mse'):12.6f} "
      f"{str(d.get('n_clips')):>8}")

# v2 arm inventory
v2 = defaultdict(dict)
for f in sorted(glob.glob(str(L / 'v2_*.log'))):
    base = Path(f).stem
    m = re.match(r'^(v2_.*)_s(\d+)$', base)
    if not m:
        continue
    v2[m.group(1)][m.group(2)] = (f, parse_success_rate(f))


def v2vals(arm):
    return [sr for (_, sr) in v2.get(arm, {}).items() if sr is not None] if arm in v2 \
        else []


def v2vals2(arm):
    return [sr for (_, sr) in v2[arm].values() if sr is not None]


p("")
p(f"  v2 arms found: {len(v2)}")
p("")
p("  beta=0 vs beta=-10 by model rung (frozen 'fz' arms):")
p(f"    {'arm base':30} {'b0 mean':>9} {'n':>3} {'bneg10':>9} {'n':>3} "
  f"{'delta':>8} {'rel%':>8}")
bases = sorted({re.sub(r'_(b0|bneg10|bpos10)$', '', a) for a in v2
                if re.search(r'_(b0|bneg10|bpos10)$', a)})
dtab = []
for base in bases:
    a0, an = f"{base}_b0", f"{base}_bneg10"
    if a0 not in v2 or an not in v2:
        continue
    v0, vn = v2vals2(a0), v2vals2(an)
    m0b, s0b, n0b = ms(v0)
    mnb, snb, nnb = ms(vn)
    if m0b is None or mnb is None:
        continue
    rel = (mnb - m0b) / m0b * 100 if m0b else float('nan')
    dtab.append((base, m0b, n0b, mnb, nnb, mnb - m0b, rel))
    p(f"    {base:30} {m0b:9.2f} {n0b:3d} {mnb:9.2f} {nnb:3d} "
      f"{mnb - m0b:+8.2f} {rel:+8.2f}")

p("")
p("  raw seed values for the above:")
for base, *_ in dtab:
    for suf in ('b0', 'bneg10'):
        a = f"{base}_{suf}"
        p(f"    {a:38} {fmt(v2vals2(a))}")

p("")
p("  'no gain at ANY tworoom rung' test (tworoom-family = tw100/twpart/twrand80):")
tw = [d for d in dtab if re.search(r'v2_(tw100|twpart|twrand80)_', d[0])]
if tw:
    pos = [d for d in tw if d[5] > 0]
    p(f"    tworoom-family rungs compared: {len(tw)};  rungs with POSITIVE delta: {len(pos)}")
    for d in tw:
        p(f"      {d[0]:32} delta={d[5]:+.2f} ({'POSITIVE' if d[5] > 0 else 'non-positive'})")
else:
    p("    NO tworoom-family rung has BOTH b0 and bneg10 arms -> cannot test")

p("")
p("  'reacher stays positive across weak-to-mid rungs' test (rc100 family):")
rc = [d for d in dtab if 'v2_rc100_' in d[0]]
if rc:
    for d in rc:
        p(f"      {d[0]:32} delta={d[5]:+.2f} ({'POSITIVE' if d[5] > 0 else 'non-positive'})")
else:
    p("    NO rc100 rung has BOTH b0 and bneg10 arms -> cannot test")


# =========================================================== CLAIM (e)
p("")
p("=" * 78)
p("CLAIM (e) TTT recovery 38-48% of hole-induced deficit (e3, e5)")
p("=" * 78)
p("  decomposition follows exp/regret_decomp.py: gap = twrand80(matched) - twpart(hole),")
p("  TTT gain = on - fz, recovered fraction = TTT/gap.  sham = extra-compute control.")
p("")
for ep in ['e3rg', 'e5rg']:
    hf = v2vals2(f'v2_twpart_{ep}_fz_b0') if f'v2_twpart_{ep}_fz_b0' in v2 else []
    ho = v2vals2(f'v2_twpart_{ep}_on_b0') if f'v2_twpart_{ep}_on_b0' in v2 else []
    hs = v2vals2(f'v2_twpart_{ep}_sham_b0') if f'v2_twpart_{ep}_sham_b0' in v2 else []
    mf = v2vals2(f'v2_twrand80_{ep}_fz_b0') if f'v2_twrand80_{ep}_fz_b0' in v2 else []
    ff = v2vals2(f'v2_tw100_{ep}_fz_b0') if f'v2_tw100_{ep}_fz_b0' in v2 else []
    p(f"  [{ep}]")
    for nm, vv in [('hole   fz  (twpart)', hf), ('hole   on  (twpart TTT)', ho),
                   ('hole   sham(twpart)', hs), ('matched fz (twrand80)', mf),
                   ('full    fz (tw100)', ff)]:
        p(f"    {nm:26} {fmt(vv)}")
    mhf, _, _ = ms(hf)
    mho, _, _ = ms(ho)
    mhs, _, _ = ms(hs)
    mmf, _, _ = ms(mf)
    if None in (mhf, mho, mmf):
        p("    -> missing an arm, cannot compute recovered fraction")
        continue
    gap = mmf - mhf
    ttt = mho - mhf
    p(f"    gap (matched - hole) = {mmf:.3f} - {mhf:.3f} = {gap:+.3f}")
    p(f"    TTT gain (on - fz)   = {mho:.3f} - {mhf:.3f} = {ttt:+.3f}")
    if gap != 0:
        p(f"    recovered fraction   = {ttt:.3f} / {gap:.3f} = {100 * ttt / gap:.2f}%"
          f"   (paper: 38-48%)")
    if mhs is not None:
        p(f"    sham gain            = {mhs:.3f} - {mhf:.3f} = {mhs - mhf:+.3f}"
          + (f"  ({100 * (mhs - mhf) / gap:.2f}% of gap)" if gap else ""))
        p(f"    content-specific     = on - sham = {mho - mhs:+.3f}")

Path('/tmp/trace_recheck_out.txt').write_text("\n".join(OUT) + "\n")
print("\n[written /tmp/trace_recheck_out.txt]")
