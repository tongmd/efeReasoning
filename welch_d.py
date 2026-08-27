#!/usr/bin/env python3
"""Welch t-test on each claim-(d) beta contrast (b0 vs bneg10)."""
import re, glob, math, statistics as st
from pathlib import Path

L = Path("/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aif-v2-backup-20260716/exp/logs")


def sr(p):
    t = Path(p).read_text(errors="ignore")
    m = re.findall(r"'success_rate':\s*([0-9.]+)", t)
    if m:
        return float(m[-1])
    m = re.findall(r"success_rate[^0-9]*([0-9.]+)", t)
    return float(m[-1]) if m else None


def vals(arm):
    out = []
    for f in sorted(glob.glob(str(L / (arm + "_s*.log")))):
        v = sr(f)
        if v is not None:
            out.append(v)
    return out


def betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c = 1.0
    d = 1 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < EPS:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log(1 - x))
    bt = math.exp(lb)
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1 - bt * betacf(b, a, 1 - x) / b


def welch(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    ma, mb = sum(a) / na, sum(b) / nb
    va, vb = st.variance(a), st.variance(b)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return None
    t = (mb - ma) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p = betai(df / 2, 0.5, df / (df + t * t))
    return t, df, p


bases = sorted({re.sub(r"_(b0|bneg10)$", "", Path(f).stem.rsplit("_s", 1)[0])
                for f in glob.glob(str(L / "v2_*_b*_s*.log"))})

print("Welch two-sided test, b0 vs bneg10 (H0: no beta effect at this rung)")
print(f"{'arm':32}{'delta':>8}{'t':>7}{'df':>6}{'p':>9}  sig(0.05)?")
res = []
for b in bases:
    a, c = vals(b + "_b0"), vals(b + "_bneg10")
    if len(a) < 2 or len(c) < 2:
        continue
    r = welch(a, c)
    if not r:
        continue
    t, df, p = r
    d = sum(c) / len(c) - sum(a) / len(a)
    res.append((b, d, p))
    print(f"{b:32}{d:+8.2f}{t:7.2f}{df:6.1f}{p:9.4f}  "
          f"{'SIG' if p < 0.05 else 'ns'}")

print()
tw = [r for r in res if re.search(r"v2_(tw100|twpart|twrand80)_", r[0])]
rc = [r for r in res if "v2_rc100_" in r[0]]
print(f"tworoom-family rungs: n={len(tw)}, "
      f"significant at 0.05: {sum(1 for r in tw if r[2] < 0.05)}")
print(f"  -> significantly POSITIVE: {sum(1 for r in tw if r[2] < 0.05 and r[1] > 0)}")
print(f"rc100 (reacher) rungs: n={len(rc)}, "
      f"significant at 0.05: {sum(1 for r in rc if r[2] < 0.05)}")
print(f"  -> significantly POSITIVE: {sum(1 for r in rc if r[2] < 0.05 and r[1] > 0)}")
print()
print("Bonferroni threshold for", len(res), "tests:", round(0.05 / len(res), 5))
print("tests surviving Bonferroni:", sum(1 for r in res if r[2] < 0.05 / len(res)))
