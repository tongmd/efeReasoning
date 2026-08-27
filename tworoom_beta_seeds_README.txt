tworoom beta seed supplement — 2026-08-27
Closes the n=1 gap in the paper's expert-data beta<0 claim (sec:reversed).

DESIGN  tworoom, policy=tworooms/lewm, evaluator=efe (mc_dropout, K=4),
        solver=cem n_steps=30, 50 episodes/run, beta in {-10, 0} x seeds {1,2,3,4}.
        beta=0 at n_steps=30 is protocol-identical to the historical 'fixed30' arm.

PROTOCOL VALIDATION (gate, defined before running)
  my beta=0 vs historical fixed30: s1 92.0 vs 92.0 (+0.0), s2 84.0 vs 86.0 (-2.0),
  s3 94.0 vs 92.0 (+2.0). mean |diff| = 1.33 pts -> setup reproduces the original pipeline.

RESULTS (all 8 verified at episode level: success_rate recomputed from the 50-element
episode_successes array, 8/8 exact match)
  beta=-10: 96.0, 88.0, 82.0, 84.0   mean 87.50 +/- 6.19
  beta=  0: 92.0, 84.0, 94.0, 92.0   mean 90.50 +/- 4.43
  paired diffs (b-10 minus b0): +4, +4, -12, -8  -> mean -3.00 +/- 8.25, signs 2+/2-
  paired t = -0.728, df = 3 (n=4, low power, indicative only)
  pooled beta=-10 with historical seed 42 (88.0): n=5, mean 87.60 +/- 5.37

CONCLUSION  No detectable beta<0 effect on TwoRoom at n=4 paired. The paper's claim that
the uncertainty penalty is null under expert-coverage data SURVIVES the seed supplement --
it is now an n=4 paired result on TwoRoom rather than a single seed. Sign split 2+/2- and
a paired mean well inside its own s.d. Note the first two seeds both gave +4.0, which in
isolation looked like a positive effect; seeds 3 and 4 reversed it. n=2 would have misled.

KNOWN BUG FIXED TO GET HERE  stable_worldmodel/plot/video_utils.py save_video raised
ValueError (could not broadcast (736,3) into (736,3,3)) from inside world.evaluate(),
destroying the metrics of completed 2-hour runs which then exited rc=0 with no
success_rate. Two earlier batches (8 runs, ~8 GPU-hours) were lost this way before the
cause was found. save_video is now wrapped fail-safe; the patch fires 50x per run
(once per episode) and is logged as "[save_video] SKIPPED (non-fatal)".
Backup of the original: video_utils.py.bak-20260827 on qz2.

STILL n=1 AND NOT FIXABLE ON QZ2  cube (all 6 beta arms), and the +beta side on
pusht/reacher. Their datasets (ogbench/cube_single_expert, pusht_expert_train.h5,
dmc/reacher_random.h5) are absent; qz2 has no external network and the historical
source host 10.193.72.183:32026 is down.
