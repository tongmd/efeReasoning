#!/usr/bin/env python3
"""Canonical aggregation for the LeWM stopping battery (main tab:stopping +
supplement tab:supp-stopping-full multi-seed cells).

Single source of truth so that main and supplement report IDENTICAL numbers
under ONE convention: mean +/- SAMPLE s.d. (ddof=1) over evaluation seeds,
mean used depth rounded to the nearest integer. Operates ONLY on
results/results.csv.

Also prints: the best-fixed row (selection rule: highest multi-seed mean
success over the tested fixed depths; single-seed depths excluded), the
best-elite vs primary depth ratios, and the primary rule's compute saving
vs the 30-iteration cap.

Run from repo root: python3 scripts/aggregate_stopping_paper.py
"""
import csv
import statistics as st
from collections import defaultdict

ENVS = ["tworoom", "pusht", "cube", "reacher"]
RULES = [
    ("elite-EFE stall (primary)", "adaCost"),
    ("best-elite stall", "hb_best_e1e-2"),
    ("mean-change", "hb_mch_e1e-1"),
    ("elite-variance", "hb_var_e3e-2"),
]
FIXED = ["fixed3", "fixed5", "fixed10", "fixed20", "fixed30", "fixed40", "fixed50"]

rows = defaultdict(list)
for r in csv.DictReader(open("results/results.csv")):
    it = float(r["mean_iters"]) if r["mean_iters"] else None
    rows[(r["env"], r["config"])].append((float(r["success"]), it))


def cell(env, cfg):
    v = rows.get((env, cfg))
    if not v:
        return None
    succ = [x[0] for x in v]
    deps = [x[1] for x in v if x[1] is not None]
    dep = f"@{st.mean(deps):.0f}" if deps else ""
    if len(succ) == 1:
        return f"{succ[0]:.1f}{dep} (n=1)"
    return f"{st.mean(succ):.1f}+/-{st.stdev(succ):.1f}{dep} (n={len(succ)})"


print("=== stopping battery: success +/- sample s.d. @ mean depth ===")
for name, cfg in RULES:
    print(f"  {name:26s} " + " | ".join(f"{env}: {cell(env, cfg)}" for env in ENVS))

print("\n=== fixed depths (multi-seed cells; best per env marked *) ===")
for env in ENVS:
    best, bestcfg = None, None
    parts = []
    for cfg in FIXED:
        v = rows.get((env, cfg))
        if not v:
            continue
        succ = [x[0] for x in v]
        m = st.mean(succ)
        tag = f"{cfg}={m:.1f}" + (f"+/-{st.stdev(succ):.1f}" if len(succ) > 1 else " (n=1)")
        parts.append(tag)
        if len(succ) > 1 and (best is None or m > best):
            best, bestcfg = m, cfg
    print(f"  {env:8s} best multi-seed: {bestcfg} ({best:.1f}) | " + ", ".join(parts))

print("\n=== primary vs best-elite depth ratios / savings vs cap 30 ===")
for env in ENVS:
    dp = st.mean([x[1] for x in rows[(env, "adaCost")] if x[1] is not None])
    db = st.mean([x[1] for x in rows[(env, "hb_best_e1e-2")] if x[1] is not None])
    print(f"  {env:8s} primary depth {dp:5.2f} (saves {100*(30-dp)/30:4.1f}% vs cap) | "
          f"best-elite {db:5.2f} | ratio {dp/db:.2f}x")
