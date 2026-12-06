#!/usr/bin/env python3
"""Canonical aggregation for the corner-hole (v3) coverage numbers.

Single source of truth for the main paper's "hole +0.5 / full -0.3 /
random-drop -0.4 paired points" sentence. Operates ONLY on the committed
logs in results/v3_coverage/.

Definition (reproduces every cell digit-for-digit): for each independently
trained model instance (base, s1, s2) of each condition, the paired delta is
success_rate(beta=-10) - success_rate(beta=0) on the near-hole goal band
(e5nr), averaged over the 5 evaluation seeds {42, 7, 123, 5, 99}; the
condition value is the mean over its 3 model instances.

Run from repo root: python3 scripts/aggregate_v3_coverage.py
"""
import re
import statistics as st

L = "results/v3_coverage"
SEEDS = [42, 7, 123, 5, 99]
CONDS = {"twpart": "hole", "tw100": "full", "twrand80": "random-drop"}


def success(path):
    txt = open(path).read()
    m = re.search(r"success_rate'?\"?\s*[:=]\s*([0-9.]+)", txt)
    if not m:
        raise SystemExit(f"no success_rate in {path}")
    return float(m.group(1))


print("=== v3 corner hole: paired near-hole success delta (b-10 minus b0) ===")
for tag, name in CONDS.items():
    per_model = []
    for inst in ["", "s1", "s2"]:
        deltas = []
        for s in SEEDS:
            b0 = success(f"{L}/v3cov_{tag}{inst}_e5nr_b0_s{s}.log")
            bm = success(f"{L}/v3cov_{tag}{inst}_e5nr_b-10_s{s}.log")
            deltas.append(bm - b0)
        per_model.append(st.mean(deltas))
    print(f"  {name:12s} per-model: " + " ".join(f"{v:+.2f}" for v in per_model)
          + f"  -> 3-model mean {st.mean(per_model):+.2f}")
