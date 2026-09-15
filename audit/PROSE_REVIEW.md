# Independent prose and evidence review

Reviewed on 2026-09-15. Editorial base: the current Overleaf checkout, `/Users/stone/efeReasoning-overleaf-codex-20260915`. This review distinguishes numbers reconstructed from available logs from historical statements that remain unsupported. No Claude review was used. The reviewer edited `sections/page_fit_appendix.tex`, the unused legacy `sections/trackf_draft.tex`, this audit report, and, after a further bounded assignment, only the `Per-solve cost regret` subsection of `main.tex`. The rest of `main.tex` and generated figures are maintained separately.

## Changes applied to the supplementary section

- The disagreement-weight caption now matches the regenerated two-panel figure: mean and SEM, then paired Student-t confidence intervals. It identifies the small positive PushT contrast as well as the two Reacher contrasts. The three survive the exploratory Holm correction across 28 comparisons, as recorded in `audit/beta_stats.json`. Rerun standard deviation is not treated as an inferential resolution threshold.
- The checkpoint-ladder text no longer asserts a causal coverage effect or an invariably positive Reacher penalty. The published grid itself has Reacher e8 at 78.4% without the penalty and 75.6% with it. Training time changes with the checkpoint; coverage is not independently manipulated in that experiment. Overlapping standard deviations do not establish equivalence.
- The difficulty-depth figure describes initial elite cost as a proxy. It is not an independently measured difficulty variable.
- The DINO-WM caption now describes the reconstructed five-seed, cap-30 experiment. It does not reuse the old three-seed, cap-50 numerical claims. The K=5 arm is fixed-depth ensemble planning, not epistemic-aware halting.
- The legacy Track F file is currently not included by `main.tex`. Its stale exclusivity and pure-content claims were nonetheless removed to prevent their reintroduction. Volume-matched and success-matched controls are distinguished.

## DINO-WM: recovered evidence and the old missing run set

The following values were independently recomputed from `results/dinowm_wall_pusht/<arm>_s{1..5}/logs.json` in `/Users/stone/tongLab/efeReasoning`. Each final mean uses the `final_eval/success_rate` key. The standard deviations below use the sample convention, ddof=1.

| Arm | Mean final success | Sample SD | Per-seed final success |
|---|---:|---:|---|
| Wall fixed30 | 0.356 | 0.0261 | .34, .40, .36, .34, .34 |
| Wall halt 1e-2 | 0.364 | 0.0434 | .34, .34, .36, .44, .34 |
| Wall halt 3e-3 | 0.356 | 0.0477 | .34, .44, .34, .34, .32 |
| Wall fixed ensemble K5 | 0.508 | 0.0657 | .56, .50, .56, .40, .52 |
| PushT fixed30 | 0.852 | 0.0390 | .90, .84, .88, .80, .84 |
| PushT halt 1e-2 | 0.852 | 0.0268 | .88, .82, .88, .84, .84 |
| PushT halt 3e-3 | 0.852 | 0.0268 | .88, .82, .88, .84, .84 |

For Wall fixed30, the common seed-mean success curve peaks at iteration 11 with mean 0.576 and ends at 0.356, a 38.194% relative decline. The five individually maximized curves have peaks .54, .56, .66, .64, .60, whose mean is .600. These are different estimands. Report the common mean-curve maximum for a single fixed-depth reference; do not substitute the larger mean of per-seed maxima without explicitly naming that oracle selection.

The implementation in `dinowm/cem_halt.py` calls `evaluator.eval_actions` during refinement and logs `plan_0/success_rate` by `step`, providing actual success-depth measurements. The `plan_0/iters_run` key is the total batch loop length; all the inspected runs reach 30. Per-instance savings instead require `plan_0/halt_iters`. In the fixed K5 arm that key is absent and candidates remain active, so an ensemble benefit cannot be attributed to adaptive stopping.

The earlier manuscript used a different three-seed/cap-50 figure and a PushT table with seeds 42, 7, and 123. Its Wall values (0.56 at depth 15 to 0.31 at depth 50, about 44%) and its PushT fixed50/halting entries have not been reverified from their original raw files. The recovered cap-30 files substantiate an over-optimization result but do not retroactively verify those historical numbers. Keep the original figure/table in version history or a clearly marked archive; do not silently present them as reconstructed evidence.

### Replacement text for the old `app:dino` table

Preferred action: replace the old three-seed/cap-50 table with the recovered five-seed/cap-30 final-success and `halt_iters` summaries. Suggested caption:

> DINO-WM PushT, recovered cap-30 evaluation (seeds 1–5). Final success is mean ± sample standard deviation. Per-instance used depth is computed from the recorded `halt_iters`, rather than the batch loop count. These runs replace the earlier three-seed/cap-50 comparison; its source logs were not recovered. Equal point means do not establish statistical equivalence.

If the old table is retained for archival purposes, the following qualification is necessary:

> Archived DINO-WM PushT cap-50 comparison from the earlier manuscript (seeds 42, 7, 123). Original run logs for these cells have not been recovered, so their reported success and allocated-depth values remain unverified. This table is not used for the present quantitative transfer claim. The reconstructed cap-30 results use a different seed set and budget.

Suggested scope for the main DINO paragraph:

> In the recovered cap-30 Wall runs, the mean fixed-depth success curve peaks at 0.576 at iteration 11 and declines to 0.356 at iteration 30. The cost-only halting rule attains 0.364 with mean depth 29.04. A fixed K=5 ensemble arm attains 0.508; that difference concerns the planning objective and stochastic rollout procedure, not earlier stopping. This five-seed experiment supports a cost-descent blind spot at the evaluated budget. It does not verify the earlier cap-50 curve or establish a universal failure of cost-based detectors.

## Per-solve regret: issues found and reconstruction applied

**Resolution:** the original block discussed below has now been replaced. `scripts/audit_cost_regret.py` selects only the exact primary `adaCost` groups from `audit/nonbeta_inputs.csv`, verifies each JSONL hash, and writes `audit/cost_regret.json`. Only 663 of 1,067 calls have complete trajectories: TwoRoom 241, Reacher 156, PushT 124, Cube 142. The missing calls are reported rather than imputed. Reconstructed mean raw regrets are 6.395, 2.723, 0.075, 0.042; means normalized by the positive iteration-3 descent are .178, .247, .007, .015. Eight zero-denominator calls are excluded only from the normalized mean; seven have positive raw regret. The new table names the trace-bearing seed subsets and no longer implies success-conditioned filtering or a matched per-episode causal comparison. The following records why the original claims were changed.

Locations refer to the subsection titled `Per-solve cost regret` and Table `tab:per_solve` (approximately lines 684–737 at review time).

### 1. Optimizer calls are not successful episodes

`lewm/adaptive_solver.py` writes a row on every optimizer call when logging is enabled. The row contains `env`, `steps_used`, first/final elite costs, and optionally `traj`; it contains no episode-success label. The inspected historical aggregation in `regret_decomp_fixed.py:133–157` reads every nonempty trajectory from every `<env>_*.jsonl`, excluding filenames containing `online`. It does not filter successful episodes.

Consequently, the caption's phrase “over all solved instances” and the paragraph's inference that this selects easier successful episodes are inconsistent with that implementation. Use **logged optimizer calls**. Any claim about success-conditioned selection requires an explicit join to episode outcomes, not an interpretation of the word “solve.”

### 2. The normalized row needs its own executable definition

The displayed normalization is

`r_ps / (c_n_min - min_t c_t)`.

The inspected historical script computes only raw regret and does not produce that normalized row. The printed denominator can be zero, including when the minimum occurs at the minimum allowed depth. It can be zero with a positive numerator if the final cost subsequently worsens. The ratio need not lie in [0,1].

Before retaining the normalized values (0.060, 0.064, 0.002, 0.002), identify their generating code, whether the denominator uses the first iteration or iteration `n_min`, the treatment of zero/near-zero denominators, the number of eligible calls, and the aggregation weighting. These details materially affect the numbers. Do not silently clamp denominators or substitute a first-iteration normalizer while retaining values generated by another definition.

If the generating calculation cannot be reconstructed, remove the normalized row and its supporting claims, retaining an explicitly labeled raw trajectory statistic. Alternatively retain it only as an archived, unverified diagnostic.

### 3. The aggregation population differs from the primary-controller success comparison

The historical glob pools different configurations and available trace files. It does not identify only the primary controller or match the sample underlying its success gap. A count-weighted average over all logged calls also gives more weight to configurations with more calls. Pooling different beta values or dynamically normalized costs can mix different objective scales.

Use an explicit run manifest/whitelist, state which configurations are included, and report per-configuration results or a justified common-cost subset. A pooled battery's raw cost statistic cannot directly validate an episode-success regret attributed to one primary configuration.

### 4. Elite-summary regret is not executed-action cost regret

The logged `c_t` is an elite-cost summary. The solver returns the updated mean action sequence; its cost need not equal the mean cost of the elites. The formula is a valid descriptive gap between logged summaries, but it should not be described as the verified loss of the executed action relative to every candidate the optimizer visited.

Suggested definition and caption, conditional on a reproducible run manifest:

> For each logged optimizer call we compute the final elite-mean cost minus the minimum elite-mean cost recorded during that call. This internal trajectory statistic measures deterioration of the logged elite summary; it is neither episode-success regret nor the evaluated cost of the executed mean action sequence. All logged calls in the listed run set are included, without conditioning on episode success. Values are descriptive and depend on the cost scale and configuration mix.

### 5. Causal and theoretical conclusions exceed this table

A larger raw gap on TwoRoom does not by itself demonstrate that EMA conservatism caused it. Near-zero elite-summary regret on Cube does not show that this statistic and the separately aggregated success gap were measured on the same sample. Replace “the blind spot measured on a single scale” and the causal TwoRoom explanation with a narrower statement that internal convergence need not certify task success.

Proposition 2 constructs incompatible success curves under indistinguishable costs. To use it specifically as a counterexample to a guarantee based on zero `r_ps`, one may choose the common cost trace monotonically decreasing. Say that the construction **permits** zero internal cost-summary regret alongside positive success regret; the displayed proposition is not itself an empirical validation of Table `tab:per_solve`.

## Verification status

The supplementary and bounded main-text edits pass `git diff --check`. Supplementary braces and LaTeX environments were checked, and referenced assets exist. The beta caption was checked against `audit/beta_stats.json`; the DINO success means and common depth-curve peak were independently re-read from local JSON logs. The new per-solve script ran successfully with exact manifest-hash checks and explicit missing/zero-denominator handling. Figure regeneration and the combined LaTeX build are performed by the main editor. Historical cap-50 evidence and the superseded pooled normalized row remain unverified; the new cap-30 and primary-subset results do not retroactively establish those old claims.
