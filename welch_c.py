#!/usr/bin/env python3
"""Significance + robustness for claims (a) and (c)."""
import re, glob, math, statistics as st
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location("w", "/root/welch_d.py")
w = importlib.util.module_from_spec(spec)
import sys
sys.modules["w"] = w
# avoid running its __main__ block output twice: exec but capture
src = Path("/root/welch_d.py").read_text().split('bases = sorted(')[0]
exec(compile(src, "welch_d_funcs", "exec"), w.__dict__)

L = Path("/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aif-v2-backup-20260716/exp/logs")


def legacy_vals(env, cfg):
    """cfg arm incl bare (no _sN) file."""
    out = []
    for f in sorted(glob.glob(str(L / f"{env}_{cfg}.log")))+ \
             sorted(glob.glob(str(L / f"{env}_{cfg}_s*.log"))):
        v = w.sr(f)
        if v is not None:
            out.append(v)
    return out


print("=== CLAIM (c) reacher: beta=0 (fixed30) vs beta=-10 ===")
a = legacy_vals("reacher", "fixed30")
b = legacy_vals("reacher", "beta-10")
print("beta=0  vals:", sorted(a), "mean", sum(a)/len(a),
      "sd", round(st.stdev(a), 4), "n", len(a))
print("beta=-10 vals:", sorted(b), "mean", sum(b)/len(b),
      "sd", round(st.stdev(b), 4), "n", len(b))
r = w.welch(a, b)
print("Welch t=%.3f df=%.2f p=%.4f -> %s" % (r[0], r[1], r[2],
      "SIG at 0.05" if r[2] < 0.05 else "ns at 0.05"))
print("relative gain %% = %.4f" % ((sum(b)/len(b) - sum(a)/len(a))/(sum(a)/len(a))*100))
print("sd ratio = %.4f" % (st.stdev(a)/st.stdev(b)))

# Levene-ish: Bartlett/F test on variance equality (2 groups -> F test)
va, vb = st.variance(a), st.variance(b)
F = va/vb
print("variance ratio F = %.3f (df %d,%d)" % (F, len(a)-1, len(b)-1))
# two-sided F p-value
dfn, dfd = len(a)-1, len(b)-1
x = dfd/(dfd+dfn*F)
pf = w.betai(dfd/2, dfn/2, x)
pf2 = 2*min(pf, 1-pf)
print("F-test two-sided p = %.4f -> %s" % (pf2, "SIG" if pf2 < 0.05 else "ns"))

print()
print("=== CLAIM (c) sensitivity: which beta=0 baseline is used ===")
for cfg in ["fixed3", "fixed5", "fixed10", "fixed30"]:
    v = legacy_vals("reacher", cfg)
    if not v:
        continue
    m = sum(v)/len(v)
    rel = (sum(b)/len(b) - m)/m*100
    print(f"  baseline reacher_{cfg:8} mean={m:6.2f} n={len(v)} -> "
          f"beta-10 rel gain = {rel:+.3f}%")

print()
print("=== CLAIM (a) pusht: beta=0 baseline sensitivity for the ~15x ratio ===")
bp50 = legacy_vals("pusht", "beta50")
print("beta=+50 vals:", bp50)
for cfg in ["fixed3", "fixed5", "fixed10", "fixed30", "fixed40", "fixed50"]:
    v = legacy_vals("pusht", cfg)
    if not v:
        continue
    m = sum(v)/len(v)
    print(f"  baseline pusht_{cfg:8} mean={m:6.2f} n={len(v)} -> "
          f"ratio vs beta+50 = {m/bp50[0]:.3f}x")
nb = legacy_vals("pusht", "beta-10")
print(f"  baseline pusht_beta-10  mean={sum(nb)/len(nb):6.2f} n={len(nb)} -> "
      f"ratio vs beta+50 = {(sum(nb)/len(nb))/bp50[0]:.3f}x")
