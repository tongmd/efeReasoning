PushT / Cube beta seed supplement — tom (7x RTX 4090), 2026-08-28
Closes the single-seed cells behind the abstract's headline collapse ratio.

WHY TOM  qz2 could not run these: no cube/pusht datasets, no external network, and no
cube/pusht LeWM checkpoints in its backup (only tworoom tw100/twpart/twrand80 and reacher
rc100). tom has network access, and HF author `quentinll` publishes lewm-{cube,pusht,
reacher,tworooms} as BOTH datasets and models (weights.pt + config.json, ~72MB each).

PIPELINE VALIDATION (gate, defined before running)  pusht fixed30 beta=0:
  tom seed1 86.0 vs published 86.0 (+0.0); tom seed2 82.0 vs published 86.0 (-4.0)
  mean abs deviation 2.0 pts -> tom reproduces the published pipeline.
Cube also aligned incidentally: new beta=0 cells 63.5+/-6.0 vs published 3-seed 63.33.

RESULTS  20/20 runs verified at episode level (success_rate recomputed from each log's own
50-element episode_successes array; 20/20 exact match, all n=50).
  pusht beta=+50, seeds 1-4 :  8.0, 10.0, 12.0,  8.0   mean  9.50 +/- 1.91  (was 6.0 at n=1)
  pusht beta=+10, seeds 1-4 : 36.0, 28.0, 32.0, 22.0   mean 29.50 +/- 5.97  (was 38.0 at n=1)
  cube  beta=0,   seeds 1-4 : 56.0, 66.0, 62.0, 70.0   mean 63.50 +/- 5.97
  cube  beta=-10, seeds 1-4 : 48.0, 68.0, 72.0, 70.0   mean 64.50 +/- 11.12
  cube  beta=+10, seeds 1-4 : 56.0, 58.0, 62.0, 66.0   mean 60.50 +/- 4.43

HEADLINE CHANGE  The abstract's "~15x collapse" came from dividing the 5-seed beta=0 mean
(88.40) by a SINGLE beta=+50 run (6.0) = 14.73x. Pairing each seed with its own beta=0 cell
gives ratios {10.75, 8.60, 7.67, 10.25} = 9.32 +/- 1.43x. 14.73x lies OUTSIDE that range:
the 6.0 was the low tail of the distribution, not a typical draw. Paper now quotes ~9x.
The qualitative claim is unaffected: the collapse is still order-of-magnitude and the
dose-response is still strictly monotone (88.40 -> 29.50 -> 9.50).

CUBE  First multi-seed beta contrast on Cube, and it SUPPORTS the expert-coverage null:
beta=-10 minus beta=0 is +1.0 +/- 7.4 over 4 paired seeds ({-8,+2,+10,0}, signs 2+/1-/1 tie).
beta=+10 minus beta=0 is -3.0 +/- 3.8 ({0,-8,0,-4}) -- not significant, but no longer the
"zero degradation at the intermediate weight" the body text claimed; wording softened.

ENVIRONMENT NOTES (three published-environment claims that did not hold)
  1. requirements/lewm_freeze.txt is unsatisfiable as written (stable-baselines3==2.9.0
     wants torch>=2.8 against the pinned sympy==1.13.1).
  2. The pinned transformers==5.13.0 CANNOT load the released checkpoints: they use the old
     HF ViT parameter names (encoder.encoder.layer.N.attention.attention.query.weight) and
     transformers 5.x renamed these with no conversion mapping. transformers==4.53.2 loads
     them strictly (18,034,478 params).
  3. PyPI stable-worldmodel==0.1.1 ships an EMPTY planning/ package, so efe.py's
     `from stable_worldmodel.planning import ShootingCostEvaluator` fails. Must install the
     git version (used 4506b1a). That editable install also silently reverted the save_video
     patch, which had to be reapplied.

STILL SINGLE-SEED  cube beta=+/-3 and +/-50; pusht beta=-50; pusht beta=-20 (n=2).
Disclosed in App. C of the paper.
