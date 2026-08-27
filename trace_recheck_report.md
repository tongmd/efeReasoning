# Headline-number re-trace against real logs

Date: 2026-08-26
Archive: `/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aif-v2-backup-20260716`
Config source (NOT in the backup, found on host): `/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/zt_25113050184/le-wm`
Scripts: `/root/trace_recheck.py`, `/root/welch_d.py`, `/root/welch_c.py`
Raw output: `/tmp/trace_recheck_out.txt`

Parsing conventions reused from `le-wm/exp/regret_decomp.py` (`parse_success_rate`,
`parse_iters_mean`) rather than reinvented.

## Summary

| claim | paper | recomputed | verdict |
|---|---|---|---|
| (a) PushT +beta collapse | ~15x | 88.40 -> 6.00 = **14.73x** | MATCHES |
| (b) halting saving vs cap | 6-27% per env | no family reproduces 6-27%; adaCost = **3.79-31.40%** | MISMATCH |
| (c) reacher beta<0 gain | +12.5%, ~6x less sd | **+12.500%**, sd ratio **6.245x** (mean diff ns, p=0.16) | MATCHES (numerically) |
| (d) no gain at ANY tworoom rung; reacher positive across weak-to-mid | as stated | 7/12 tworoom deltas POSITIVE; reacher e3 NEGATIVE; **0/20 rungs significant** | MISMATCH as worded |
| (e) TTT recovery | 38-48% | e3 = **37.60%**, e5 = **47.96%** | MISMATCH (lower bound 37.6 != 38) |

## Two provenance corrections to the scout's report

1. **The cap IS logged.** Scout said the (b) denominator is never logged. It is:
   every adaptive log prints `iters mean 9.8/30 (min 4, max 30)` — the `/30` is the cap.
   Verified caps present in logs: `238` lines with `/30`, `6` with `/50`.
2. **`pusht_ada50` runs at cap 50, not 30.** Computing its saving against 30 yields a
   nonsensical -32%. Every arm's cap must be read from its own log.

Also: `regret_decomp.py::parse_iters_mean` takes `m[-1]`, but each log prints **two**
`iters mean` lines (two CEM solves per episode), so it silently returns only the second
solve. It disagrees with the pooled-jsonl aggregate on **103 of 122** arms. The pooled
jsonl mean is authoritative — it reproduces `results.csv` `mean_iters` **exactly on all
122 populated rows, 0 mismatches**. Do not use that function for paper numbers.

## Depth confound in (c) is RESOLVED (scout had it as UNKNOWN)

`beta_sweep.sh` omits `solver.n_steps` while `grid_env.sh` sets it. The default resolves:
`lewm/config/eval/reacher.yaml` has `defaults: - solver: cem`, and
`lewm/config/eval/solver/cem.yaml` has `n_steps: 30`. So the beta arms ran at depth 30,
matching `fixed30`. Caveat: the repo is **not a git repo** (`git log` -> "fatal: not a git
repository"), so I cannot prove the config was unchanged between the run date and today.
Depth match is established by current config text, not by version history.

## (a) PushT dose-response — MATCHES

beta=0 reference is `pusht_fixed30` (grid_env.sh runs `evaluator.beta=0 solver=cem
solver.n_steps=30`).

```
beta=  0  (pusht_fixed30)  mean=88.400 sd=5.55 n=5 vals=[82.0, 86.0, 86.0, 92.0, 96.0]
beta=-50                   mean=86.000 n=1
beta=-20                   mean=89.000 sd=7.07 n=2
beta=-10                   mean=89.000 sd=5.48 n=6
beta= -3                   mean=91.333 sd=4.16 n=3
beta=+10                   mean=38.000 n=1
beta=+50                   mean= 6.000 n=1
ratio 88.400 / 6.000 = 14.733x   absolute drop = 82.4 points
```

Robust to baseline choice — ratio is 14.7x against fixed30, 14.7x against fixed50,
15.3x against fixed10, 14.8x against beta=-10. "~15x" is safe.
Caveat stands: beta=+10 and +50 are **single-seed**, so the collapse has no dispersion.

## (b) halting compute saving — MISMATCH

122 arms have per-episode `steps_used`. Per-env envelope over ALL halting arms, each
against its own logged cap:

```
tworoom  n_arms=31  %saved   0.00 .. 89.79
pusht    n_arms=35  %saved   0.00 .. 89.77
reacher  n_arms=29  %saved   0.00 .. 89.84
cube     n_arms=27  %saved   0.00 .. 87.75
```

The 6-27% window is not the envelope and not any single named family:

```
adaCost (grid_env.sh default, 1 seed each)
  tworoom mean_used=20.581/cap30 -> 31.40%
  pusht   mean_used=28.344/cap30 ->  5.52%
  reacher mean_used=22.222/cap30 -> 25.93%
  cube    mean_used=28.862/cap30 ->  3.79%
  envelope 3.79% .. 31.40%
adaCost all seeds  -> 3.79% .. 31.40%
adaEFE  all seeds  -> 0.60% .. 17.12%
adaCost+adaEFE     -> 0.60% .. 31.40%
```

Closest candidate (adaCost) is **3.79-31.40%**, not 6-27%. Only 34 of 122 arms fall in
6-27%. **19 arms never halted at all** (0% saved): all four envs' `hb_eli_t06/t08/t09`
and `hb_esc_t08`, plus `reacher/cube hb_mch_e3e-2` and `cube_traj30`. Meanwhile
`hb_esc_t12` saves ~90% but costs success (pusht 56.0 vs 94-96 elsewhere).

Recommendation: replace "6-27%" with the adaCost per-env numbers above and name the
family, or drop the range. Do not ship 6-27% — I could not reproduce it from any subset.

## (c) reacher beta<0 — numbers MATCH, significance does not support the framing

```
beta= 0  (reacher_fixed30)  vals=[64.0, 74.0, 78.0]        mean=72.000 sd=7.2111 n=3
beta=-10 (reacher_beta-10)  vals=[80.0, 80.0, 82.0, 82.0]  mean=81.000 sd=1.1547 n=4
relative gain = (81-72)/72 = 12.5000%      (paper: 12.5%)
sd ratio      = 7.2111/1.1547 = 6.245x     (paper: ~6x)
Welch t=2.141 df=2.08 p=0.1608 -> ns at 0.05
variance F=39.0 two-sided p=0.0143 -> SIG
```

Both headline numbers reproduce exactly. But the **mean gain is not significant**
(p=0.16, n=3 vs 4); the **dispersion reduction is** (p=0.014). The defensible claim is
the variance one, not the mean one. Also note the 12.5% is baseline-sensitive: vs
`fixed5` it would be +30.6%, vs `fixed3` +19.1%. `fixed10` and `fixed30` both give 12.5%.

## (d) model-quality ladder — MISMATCH as worded

Probe error (`exp/logs/probe_v2_*.json`, n_clips=512 each):

```
rung          onestep_mse  rollout_mse
rc100_e1         0.439697     0.826120
rc100_e2         0.130505     0.223221
rc100_e3         0.087675     0.141086
rc100_e5         0.122042     0.203736   <- non-monotonic vs e3
rc100_e8         0.035137     0.025225
tw100_e3         0.506509     0.940366
tw100_e5         0.079944     0.138741
twpart_e3        0.298006     0.483026
twpart_e5        0.267212     0.442258
twrand80_e3      0.340849     0.544341
twrand80_e5      0.314372     0.497686
```

beta=0 vs beta=-10 per rung (delta = bneg10 - b0; b0 n=5, bneg10 n=3 or 5):

```
arm                          b0    n   bneg10  n    delta    rel%   Welch p
v2_rc100_e2_fz             48.00   5   51.20   5   +3.20   +6.67    0.5936 ns
v2_rc100_e3_fz             52.00   5   48.67   3   -3.33   -6.41    0.1559 ns
v2_rc100_e3_on             50.80   5   44.00   3   -6.80  -13.39    0.2192 ns
v2_rc100_e5_fz             44.40   5   51.20   5   +6.80  +15.32    0.2061 ns
v2_rc100_e5_on             44.80   5   50.67   3   +5.87  +13.10    0.1561 ns
v2_rc100_e8_fz             68.80   5   70.80   5   +2.00   +2.91    0.7064 ns
v2_tw100_e3rg_fz           78.40   5   76.67   3   -1.73   -2.21    0.5065 ns
v2_tw100_e3rg_on           80.40   5   81.33   3   +0.93   +1.16    0.7054 ns
v2_tw100_e5rg_fz           78.00   5   77.33   3   -0.67   -0.85    0.8732 ns
v2_tw100_e5rg_on           78.40   5   78.00   3   -0.40   -0.51    0.8938 ns
v2_twpart_e3rg_fz          37.20   5   33.33   3   -3.87  -10.39    0.5204 ns
v2_twpart_e3rg_on          56.00   5   57.33   3   +1.33   +2.38    0.7078 ns
v2_twpart_e5rg_fz          44.00   5   46.00   3   +2.00   +4.55    0.5357 ns
v2_twpart_e5rg_on          62.80   5   63.33   3   +0.53   +0.85    0.9340 ns
v2_twrand80_e3rg_fz        87.20   5   90.67   3   +3.47   +3.98    0.3259 ns
v2_twrand80_e3rg_on        87.60   5   87.33   3   -0.27   -0.30    0.9466 ns
v2_twrand80_e5rg_fz        83.20   5   83.33   3   +0.13   +0.16    0.9642 ns
v2_twrand80_e5rg_on        80.00   5   81.33   3   +1.33   +1.67    0.7516 ns
v2_anchor_rg_fz            75.33   3   78.67   3   +3.33   +4.42    0.6189 ns
v2_anchor_rg_on            74.00   3   77.33   3   +3.33   +4.50    0.5513 ns
```

- "no gain at ANY tworoom rung": **FALSE as stated.** 7 of 12 tworoom-family deltas are
  positive (up to +3.47 on twrand80_e3rg_fz).
- "reacher stays positive across weak-to-mid rungs": **FALSE as stated.** rc100_e3 is
  negative on both fz (-3.33) and on (-6.80), sitting between positive e2 and e5.
- **0 of 20 rungs is significant at 0.05**; Bonferroni threshold 0.0025, 0 survive.

So the sign pattern the claim rests on is within noise in both directions. The honest
statement is "no rung shows a detectable beta effect (all p>0.15, n=3-5)", which still
supports coverage-not-quality but cannot be phrased as a directional per-rung result.
Note also the sign flips would be reported off a 5-seed vs 3-seed imbalance.

## (e) TTT recovery — MISMATCH (boundary)

Decomposition per `regret_decomp.py`: gap = twrand80(matched) - twpart(hole),
TTT = on - fz, recovered = TTT/gap. All arms n=5.

```
[e3rg]
  hole fz   (twpart)    mean=37.200 sd=6.10 n=5
  hole on   (twpart)    mean=56.000 sd=3.16 n=5
  hole sham (twpart)    mean=46.400 sd=3.58 n=5
  matched fz(twrand80)  mean=87.200 sd=4.60 n=5
  full fz   (tw100)     mean=78.400 sd=5.18 n=5
  gap=+50.000  TTT=+18.800  recovered = 18.8/50.0 = 37.60%
  sham=+9.200 (18.40% of gap)   content-specific (on-sham) = +9.600
[e5rg]
  hole fz               mean=44.000 sd=4.24 n=5
  hole on               mean=62.800 sd=8.79 n=5
  hole sham             mean=55.600 sd=7.13 n=5
  matched fz            mean=83.200 sd=3.03 n=5
  full fz               mean=78.000 sd=3.16 n=5
  gap=+39.200  TTT=+18.800  recovered = 18.8/39.2 = 47.96%
  sham=+11.600 (29.59% of gap)  content-specific (on-sham) = +7.200
```

The upper bound is right (47.96 -> 48). The lower bound is **37.60%, not 38%** — the
paper rounds the wrong way. Fix to "38-48%" -> **"37.6-48.0%"** or "roughly 38-48%".
Note the sham control absorbs 18-30% of the gap, so the content-specific effect is
+9.6 / +7.2 points, not the full +18.8; if the paper attributes all of 37.6-48% to
learned content that overstates it.

Also confirmed: `regret_decomp.py`'s own hardcoded verification targets
("paper: +18.8", "paper: +9.2") reproduce exactly — e3 TTT=+18.8, sham=+9.2.

## Actions before submission

1. (b) Replace 6-27% with adaCost per-env values (3.79/5.52/25.93/31.40) and name the
   family, or cut the range. Currently unreproducible.
2. (e) Change 38-48% to 37.6-48.0%.
3. (d) Rewrite as a null result across rungs; do not assert per-rung sign.
4. (c) Lead with the variance reduction (p=0.014), not the mean gain (p=0.16).
5. (a) Keep ~15x; add that +beta cells are single-seed.
6. Stop using `regret_decomp.py::parse_iters_mean` (returns 2nd solve only).
7. Archive `exp/q*.txt` + launcher scripts with the logs — no log echoes its own
   hyperparameters, so those files are the only decode.
