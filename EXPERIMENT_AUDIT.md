# Experiment Audit Report

**Date**: 2026-09-15  
**Auditor**: Fresh independent Codex sub-agent; `fork_turns=none`; requested `gpt-5.5` with `xhigh` reasoning; no Claude or external service calls.  
**Project**: EFE reasoning / LeWM planner evidence  
**Overall verdict**: WARN

The beta-grid integrity check passes. I validated 3,200/3,200 base cells, 0 missing base cells, 0 bad base logs, 0 Hydra config mismatches, and 0 selected-start-index mismatches. The current Overleaf `scripts/audit_beta_grid.py` rerun into `integrity_review/overleaf_audit_rerun/` reproduced `audit/beta_stats.json` and `audit/raw_log_sha256.json` exactly.

The WARN is for scope-limited evidence rather than beta-result integrity: non-beta evidence was checked through regenerated audit artifacts and selected load-bearing paper claims, not by exhaustively rerunning every non-beta raw statistic. One inline `\reviewcomment{...}` remains in `main.tex:892` documenting the incomplete TD-MPC2 spread-normalized appendix cells. Normal compilation hides review comments unless `\ReviewBuild` is defined (`main.tex:19-23`), so this is an incomplete-evidence/source-caveat item rather than a clean-PDF defect.

## Scope

Primary inputs were the current Overleaf source under `/Users/stone/efeReasoning-overleaf-codex-20260915`, live LeWM code under `/Users/stone/tongLab/efeReasoning/lewm`, raw beta-grid logs/configs under `/Users/stone/efe-audit-evidence-20260915/tom/grid`, and regenerated Overleaf audit artifacts under `/Users/stone/efeReasoning-overleaf-codex-20260915/audit`. I wrote only under `/Users/stone/efe-audit-evidence-20260915/integrity_review`.

Canonical derived files:

- `/Users/stone/efe-audit-evidence-20260915/integrity_review/INTEGRITY_RECOMPUTE.json`
- `/Users/stone/efe-audit-evidence-20260915/integrity_review/INPUT_HASHES.json`
- `/Users/stone/efe-audit-evidence-20260915/integrity_review/overleaf_audit_rerun/beta_stats.json`

## Checks

### A. Ground-truth provenance: PASS

The audited evaluation is simulator evaluation with dataset-derived start and goal targets. `eval.py:40-47` loads an HDF5 dataset, `eval.py:109-132` computes valid dataset start rows and samples them by seed, and `eval.py:145-153` calls `world.evaluate` with the dataset, selected start steps, goal offset, episode ids, and configured environment callables. The environment configs define dataset-backed state/goal setters: `pusht.yaml:27-45`, `tworoom.yaml:26-43`, `reacher.yaml:26-45`, and `cube.yaml:32-56`.

I found no model-output-derived fake ground truth in the audited LeWM beta-grid path.

### B. Score normalization: PASS

Reported success is computed from episode outcomes, and each audited beta log satisfies `success_rate == 100 * mean(episode_successes)`. The EFE cost path computes the pragmatic objective at `efe.py:70`, MC-dropout disagreement at `efe.py:72-80`, stores both components at `efe.py:82-83`, and applies beta at `efe.py:93-99`. The raw beta-grid config sets `K=4`, `mc_dropout=true`, and `norm_beta=false` in `evaluator/efe.yaml:4-7`; the CEM grid uses 300 samples, 30 elites, and 30 steps in `solver/cem.yaml:3-6`.

The scale-matched appendix uses a separate dimensionless beta normalizer and is now described as a sensitivity study, not as normalized performance.

### C. Result file existence and recompute: PASS

`INTEGRITY_RECOMPUTE.json:613-614` records `bad_logs=[]` and `base_cells_ok=3200`; `INTEGRITY_RECOMPUTE.json:869` records `config_bad=[]`; `INTEGRITY_RECOMPUTE.json:1767` records `selected_indices_mismatch_count=0`. The current Overleaf beta artifact records `base_runs=3200` and `episodes=160000` in `audit/beta_stats.json:2-3`. The Overleaf audit script enforces a complete expected grid and raises on missing/extra base cells in `scripts/audit_beta_grid.py:43-45`.

The recomputed beta means/deltas match `audit/beta_stats.json` exactly at row level for `n`, mean, sample SD, paired delta, and paired-difference SD. The rerun of `scripts/audit_beta_grid.py` into `integrity_review/overleaf_audit_rerun/` produced exactly equal `beta_stats.json` and `raw_log_sha256.json`.

### D. Load-bearing code path reachability: PASS

The solver calls the EFE evaluator in `adaptive_solver.py:142`, reads `last_pragmatic` and `last_epistemic` at `adaptive_solver.py:180-185`, evaluates halt conditions at `adaptive_solver.py:262-267`, and logs per-solve records at `adaptive_solver.py:274-286`. Online evaluation calls `world.evaluate` per round at `eval_online.py:223-231` and aggregates episode successes at `eval_online.py:240-245`. The online adapter restricts training to predictor parameters at `online_adapter.py:145-159` and applies the task loss/update at `online_adapter.py:353-398`.

This pass traced the load-bearing paths used by the paper claims. It was not an exhaustive dead-code audit of the full repository.

### E. Scope assessment: WARN

The paper now states most limitations directly. `main.tex:306-307` limits the evidence to near-fully-observed short-horizon control, a particular online update recipe and coverage manipulation, small-seed controller comparisons, threshold-selection history, and run-manifest gaps. `main.tex:699-715` defines the per-solve regret normalizer and zero-denominator handling. `main.tex:719-723` states that the per-solve table uses complete trajectories only and is distinct from full-seed success comparisons; `main.tex:730-736` reports 663 full-trace calls, 404 missing endpoint-only calls, and 8 zero-denominator calls.

The remaining incomplete-evidence caveat is `main.tex:892`, where an inline `\reviewcomment{...}` records that the same 19 TD-MPC2 tasks should be completed at every spread-normalized dose before treating the appendix table as cross-family replication. The surrounding prose already says unequal task subsets prevent a direct dose-response comparison. Because `\reviewcomment` is hidden unless `\ReviewBuild` is defined, this does not affect the default clean PDF; it is a source-level caveat for the incomplete columns.

### F. Evaluation type: simulation_only / dataset-derived target evaluation

The evaluation type is simulation-only control evaluation with dataset-derived start/goal targets and simulator success outcomes. It is not human evaluation, not synthetic self-agreement, and not an official external benchmark server evaluation.

### Renderer provenance: PASS

Renderer provenance is mixed, not all-OSMesa. `status.log:1-6` shows PushT starts with `gl=egl` while TwoRoom/Reacher/Cube use `gl=osmesa`; the n=100 queue records the same pattern in `queue_n100.txt:1-32` and `queue_n100.txt:2529-2560`. `INTEGRITY_RECOMPUTE.json:2043-2058` records queue renderer counts by environment, and `INTEGRITY_RECOMPUTE.json:2061` records `queue_renderer_mismatches=[]`. Older status entries without renderer fields are tracked separately: `INTEGRITY_RECOMPUTE.json:2151` records 645 START lines without renderer fields.

## Claim impact

- Beta-grid claims: supported for the audited current source.
- Positive-beta collapse claims: supported; PushT beta0/beta10/beta50 are 86.24/31.58/8.18 and beta0/beta50 collapse ratio is 10.5428.
- Reversed-beta benefit claims: supported as modest mean effects under paired Student-t intervals/Holm adjustment from `audit/beta_stats.json`; independent bootstrap intervals are sensitivity evidence, not the reported interval source.
- DINO-WM Wall claims: current source matches recovered cap-30 evidence.
- TD-MPC2 shared-threshold claims: current main-table row matches `nonbeta_statistics.json`; spread-normalized appendix cells remain incomplete and should not be framed as paired cross-family dose response.
