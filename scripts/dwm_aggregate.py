#!/usr/bin/env python3
"""Aggregate the DINO-WM battery results by arm across seeds.

Reads every logs.json under the results dir, groups runs by arm (the job name
with the trailing _s<seed> stripped), and reports the peak and budget (final
eval) success per seed plus the multi-seed mean/sd. This is the number that
tests the paper's Wall claims: peak 0.56+-0.02 -> budget 0.31+-0.07, ~44%
collapse, in every seed; and the ensemble-mean arm blunting the collapse.
"""
import glob
import json
import os
import statistics as st
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else \
    "/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aaai27-qz2-runs/logs_dwm"


def read(f):
    curve, final = [], None
    for line in open(f):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        for k, v in d.items():
            if k == "final_eval/success_rate":
                final = v
            elif k.endswith("success_rate") and "final" not in k:
                curve.append(v)
    return curve, final


def seed_of(name):
    return name.rsplit("_s", 1)[1] if "_s" in name else "?"


def arm_of(name):
    return name.rsplit("_s", 1)[0]


arms = {}
for d in sorted(glob.glob(BASE + "/*/logs.json")):
    name = os.path.basename(os.path.dirname(d))
    curve, final = read(d)
    if not curve:
        continue
    arms.setdefault(arm_of(name), []).append((seed_of(name), max(curve), final))

for arm in sorted(arms):
    rows = sorted(arms[arm])
    seeds = [s for s, _, _ in rows]
    peaks = [p for _, p, _ in rows]
    fins = [f for _, _, f in rows if f is not None]
    line = "%s: n=%d seeds=%s" % (arm, len(rows), seeds)
    print(line)
    pm = "  peak: %s  mean=%.3f" % ([round(p, 3) for p in peaks], st.mean(peaks))
    if len(peaks) > 1:
        pm += " sd=%.3f" % st.pstdev(peaks)
    print(pm)
    if fins:
        fm = "  budget: %s  mean=%.3f" % ([round(f, 3) for f in fins], st.mean(fins))
        if len(fins) > 1:
            fm += " sd=%.3f" % st.pstdev(fins)
        print(fm)
        if peaks and st.mean(peaks) > 0:
            drop = 1 - st.mean(fins) / st.mean(peaks)
            print("  collapse: %.0f%% (peak_mean -> budget_mean)" % (drop * 100))
