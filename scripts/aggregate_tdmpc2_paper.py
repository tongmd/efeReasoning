#!/usr/bin/env python3
"""Canonical TD-MPC2 aggregation for the AAAI paper (main + supplement).

Single source of truth for every TD-MPC2 number that appears in the paper.
Operates ONLY on the committed logs in results/tdmpc2/. Run from repo root:

    python3 scripts/aggregate_tdmpc2_paper.py

Produces:
  (A) spread-normalized dose-response: aggregate return as % of the per-task
      beta=0 fixed-depth baseline (td_calib_*), averaged over 19 DMControl
      tasks. All available evaluation seeds per (task, bhat) are averaged.
  (B) halt-eps threshold sensitivity: for eps in {3e-3, 1e-2, 3e-2}, aggregate
      return as % of the *best per-task fixed depth*, PAIRED per evaluation
      seed. For each (task, seed) the halt run is divided by the best of the
      matched-seed fixed-depth runs (depths {3,6,9,12}); ratios are averaged
      over seeds within a task, then over tasks. Seeds present: {2,3,4,5}.
      Also reports the per-seed task-mean range (the main-text 98.6-99.4 claim)
      and the mean best-fixed depth (compute-savings denominator).
"""
import glob, json, os, re, statistics as st
from collections import defaultdict, Counter

# Defaults reproduce the committed 10-episode corpus exactly. Override to
# aggregate another wave through this identical code path, so a comparison
# between waves cannot be confounded by a difference in aggregation:
#   TDM_DIR=results/tdmpc2_30ep TDM_SUFFIX=30 python3 scripts/aggregate_tdmpc2_paper.py
# TDM_SUFFIX is appended to each arm name (td_calib -> td_calib30), matching the
# naming the 30-episode wave writes.
L = os.environ.get("TDM_DIR", "results/tdmpc2")
SUF = os.environ.get("TDM_SUFFIX", "")


def last(path):
    row = None
    for ln in open(path):
        ln = ln.strip()
        if ln:
            row = json.loads(ln)
    return row


def load(prefix):
    """dict[(task, seed)] -> final row, for files named {prefix}_{task}_s{seed}.jsonl"""
    d = {}
    for f in glob.glob(f"{L}/{prefix}_*.jsonl"):
        m = re.match(rf"{re.escape(prefix)}_(.+)_s(\d+)\.jsonl$", os.path.basename(f))
        if not m:
            continue
        r = last(f)
        if r:
            d[(m.group(1), int(m.group(2)))] = r
    return d


# ---------- (A) spread-normalized dose-response ----------
base = {}
for f in glob.glob(f"{L}/td_calib{SUF}_*.jsonl"):
    r = last(f)
    if r:
        base[r["task"]] = r["return_mean"]

sp = defaultdict(lambda: defaultdict(list))  # task -> bhat -> [pct,...]
BH = {"m1": -1.0, "m03": -0.3, "p03": 0.3, "p1": 1.0}
for f in glob.glob(f"{L}/td_sp{SUF}_*.jsonl"):
    m = re.match(rf"td_sp{re.escape(SUF)}_(.+)_bh(m1|m03|p03|p1)(?:_s\d+)?\.jsonl$",
                 os.path.basename(f))
    if not m:
        continue
    task, bh = m.group(1), BH[m.group(2)]
    r = last(f)
    if r and task in base and base[task] > 0:
        sp[task][bh].append(100.0 * r["return_mean"] / base[task])

print("=== (A) spread-normalized dose-response: return %% of beta=0 baseline ===")
agg = defaultdict(list)
for task in sp:
    for bh, vals in sp[task].items():
        agg[bh].append(sum(vals) / len(vals))
for bh in (-1.0, -0.3, 0.3, 1.0):
    if agg[bh]:
        v = sorted(agg[bh])
        below = sum(1 for x in v if x < 100.0)
        print(f"  bhat={bh:+.1f}: mean {st.mean(v):5.1f}%  median {st.median(v):5.1f}%  "
              f"min {v[0]:5.1f}%  max {v[-1]:5.1f}%  below-baseline {below}/{len(v)} tasks")

# ---------- (B) halt-eps threshold sensitivity ----------
fix = {d: load(f"td_fix{d}{SUF}") for d in (3, 6, 9, 12)}
bestfix = {}  # (task, seed) -> best fixed-depth return at matched seed
for d, tab in fix.items():
    for k, r in tab.items():
        bestfix[k] = max(bestfix.get(k, -1e18), r["return_mean"])

# mean best-fixed depth (argmax over depths), for the compute-savings denominator
wins = Counter()
for k in set().union(*[set(t) for t in fix.values()]):
    best, bd = None, None
    for d in (3, 6, 9, 12):
        r = fix[d].get(k)
        if r and (best is None or r["return_mean"] > best):
            best, bd = r["return_mean"], d
    if bd:
        wins[bd] += 1
mean_best_depth = st.mean([d for d, c in wins.items() for _ in range(c)])

print("\n=== (B) halt-eps threshold sensitivity (%% of best per-task fixed depth) ===")
for prefix, eps in [("td_halt3e3", "3e-3"), ("td_halt1e2", "1e-2"), ("td_halt3e2", "3e-2")]:
    h = load(f"{prefix}{SUF}")
    per, iters, byseed = defaultdict(list), defaultdict(list), defaultdict(list)
    for (t, s), r in h.items():
        if bestfix.get((t, s), 0) <= 0:
            continue
        pct = 100.0 * r["return_mean"] / bestfix[(t, s)]
        per[t].append(pct)
        iters[t].append(r["iterations_mean"])
        byseed[s].append(pct)
    task_pct = [sum(v) / len(v) for v in per.values()]
    task_it = [sum(v) / len(v) for v in iters.values()]
    seed_means = {s: sum(v) / len(v) for s, v in byseed.items()}
    lo, hi = min(seed_means.values()), max(seed_means.values())
    print(f"  eps={eps}: {st.mean(task_pct):.1f} +/- {st.pstdev(task_pct):.1f} %best-fixed | "
          f"iters={st.mean(task_it):.2f} | ntasks={len(task_pct)} seeds={sorted(byseed)} "
          f"| per-seed range=[{lo:.1f},{hi:.1f}]")
print(f"\n  best-fixed argmax depth distribution: {dict(sorted(wins.items()))} -> mean {mean_best_depth:.1f}")
print(f"  halt(3e-3) 3.78 iters ~= {3.78/mean_best_depth:.2f} of mean best-fixed depth; "
      f"{3.78/12:.2f} of deepest tested depth (12)")
