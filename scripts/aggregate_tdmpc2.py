#!/usr/bin/env python3
"""Aggregate qz-fudan TD-MPC2 results: spreadnorm dose-response + multi-seed halting."""
import glob
import json
import os
from collections import defaultdict

L = "/root/efeexp/logs"

def last_row(path):
    row = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
    return row

# ---- spreadnorm: return as % of the task's beta=0 fixed-6 baseline (calib run)
base = {}
for f in glob.glob(f"{L}/td_calib_*.jsonl"):
    r = last_row(f)
    if r:
        base[r["task"]] = r["return_mean"]

sp = defaultdict(dict)  # task -> bhat -> pct
for f in glob.glob(f"{L}/td_sp_*.jsonl"):
    name = os.path.basename(f)[6:-6]  # strip td_sp_ / .jsonl
    if "_s2" in name or "_s3" in name:
        continue  # dogwalk seed reps handled separately
    task, tag = name.rsplit("_bh", 1)
    bh = tag.replace("m", "-").replace("p", "+")
    bh = {"-1": -1.0, "-03": -0.3, "+03": 0.3, "+1": 1.0}.get(bh)
    r = last_row(f)
    if r and task in base and bh is not None and base[task] > 0:
        sp[task][bh] = 100.0 * r["return_mean"] / base[task]

print("=== spreadnorm: return % of beta=0 baseline (per task) ===")
print(f"{'task':<22}" + "".join(f"{b:>9}" for b in (-1.0, -0.3, 0.3, 1.0)))
agg = defaultdict(list)
for task in sorted(sp):
    cells = []
    for b in (-1.0, -0.3, 0.3, 1.0):
        v = sp[task].get(b)
        cells.append(f"{v:8.1f}%" if v is not None else "      --")
        if v is not None:
            agg[b].append(v)
    print(f"{task:<22}" + "".join(cells))
print(f"{'MEAN':<22}" + "".join(
    f"{sum(agg[b])/len(agg[b]):8.1f}%" if agg[b] else "      --"
    for b in (-1.0, -0.3, 0.3, 1.0)))
print(f"n complete: " + ", ".join(f"bhat {b}: {len(agg[b])}/19" for b in (-1.0, -0.3, 0.3, 1.0)))

# ---- halting: % of best fixed depth, multi-seed
print("\n=== halting eps=3e-3 vs best fixed (per seed aggregates) ===")
for seed in (1, 2, 3, 4, 5):
    pcts, depths = [], []
    for f in glob.glob(f"{L}/td_halt3e3_*_s{seed}.jsonl"):
        task = os.path.basename(f)[len("td_halt3e3_"):-len(f"_s{seed}.jsonl")]
        h = last_row(f)
        if not h:
            continue
        best = None
        for d in (3, 6, 9, 12):
            fr = last_row(f"{L}/td_fix{d}_{task}_s{seed}.jsonl") if os.path.exists(f"{L}/td_fix{d}_{task}_s{seed}.jsonl") else None
            if fr:
                best = max(best or -1e9, fr["return_mean"])
        if seed == 1 and best is None and task in base:
            best = base[task]  # seed-1 grid ran in the original campaign, fall back to calib fixed-6
        if best and best > 0:
            pcts.append(100.0 * h["return_mean"] / best)
            depths.append(h["iterations_mean"])
    if pcts:
        print(f"seed {seed}: {sum(pcts)/len(pcts):6.1f}% of best-fixed @ depth {sum(depths)/len(depths):4.2f}  (n={len(pcts)}, worst {min(pcts):5.1f}%)")

# ---- dogwalk weak-model bhat=-1 replication
print("\n=== dog-walk bhat=-1 across eval seeds ===")
for f in sorted(glob.glob(f"{L}/td_sp_dog-walk_bhm1*.jsonl")):
    r = last_row(f)
    if r and "dog-walk" in base:
        print(f"{os.path.basename(f)}: {100.0*r['return_mean']/base['dog-walk']:.1f}% of baseline")
