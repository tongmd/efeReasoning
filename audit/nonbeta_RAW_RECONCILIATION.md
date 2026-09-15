# Non-beta raw-data reconciliation

Date: 2026-09-15. Author: Codex. This was an arithmetic/provenance audit, **not a zero-context review**: the auditor previously read the conversation history. No Claude review was used.

## Data accessed and preserved

Read-only retrievals from:

- `tom:/datadisk4/zt/efe/qz2_v2_logs/` to `nonbeta_raw/qz2_v2_logs/` (939 files).
- `tom:/datadisk4/zt/efe/qz2_tworoom/` to `nonbeta_raw/qz2_tworoom/`.
- `kiti:~/efeexp/logs30/` to `nonbeta_raw/tdmpc2_kiti_logs30/`.
- `gdrive:ICLR27-efeReasoning-archive/results/qz2-regret2x2/` to `nonbeta_raw/regret2x2/`; copied the 20 factorial run logs, status, queue, archive README, and recorded Git commit. The original code-snapshot archive was not needed for the arithmetic pass.

Also inspected the independent code checkout's `results/` directories: `tdmpc2/`, `tdmpc2_30ep/`, `tdmpc2_kiti/`, `dinowm_wall_pusht/`, `v3_coverage/`, and `results.csv`. The suggested remote `kiti:~/tongLab/efeReasoning/exp/logs` does not exist at audit time.

The supplied Kiti archives were inventoried without extracting over existing evidence: `grid_k1_k2.tar.gz` contains ladder/reproduction logs and Hydra metadata; `k4grid.tar.gz`/`k4low.tar.gz` contain the separate TD uncertainty-weight sweeps. They do not supply the missing earlier DINO cap-50 or first-sample online run sets.

## Validation performed

The initial independent scanner parsed 681 LeWM logs across the recovered directories and released v3 coverage directory. All 681 contain 50 episode booleans and a logged success rate agreeing with their mean. Six other files lack a success summary and are listed separately; these include training/setup logs rather than six missing selected table cells. `nonbeta_log_inventory.csv` records each pathname, SHA-256, denominator, and summary count. `nonbeta_log_groups.csv` supplies both population and sample standard deviations to expose the old convention.

For the tables, `scripts/nonbeta_tables.py` independently re-parses the selected raw logs, asserts exactly one success result and 50 valid booleans, checks TD histogram consistency, and emits exact filenames/hashes and statistics. All revised tables use **sample standard deviation, ddof=1**. LeWM depths average each seed's mean over its logged planner calls, then average seeds equally. Unsuffixed LeWM names use the release convention of evaluation seed 42; suffixed names encode the seed. Full checkpoint identity cannot be reconstructed merely from those names.

The TD records contain aggregated `return_mean`/`return_std`, not per-episode return vectors. Recorded `episodes=30`, `plan_calls`, the halt histogram, and `iterations_mean` agree. This verifies arithmetic over the run summaries, not an independent reconstruction of each episode's return or simulator execution.

## Controller and stopping tables

The success means and mean depths in the primary/best-elite rows reproduce. Previously printed dispersions were predominantly population SDs, although captions said only s.d. The corrected rows are:

| Environment | Fixed mean ± sample SD | Primary mean ± sample SD @ depth | Best-elite mean ± sample SD @ depth |
|---|---:|---:|---:|
| TwoRoom | 90.0 ± 3.5 @ 30 | 88.0 ± 5.1 @ 22.0 | 89.3 ± 5.8 @ 9.3 |
| PushT | 88.4 ± 5.5 @ 30 | 87.2 ± 6.4 @ 28.3 | 87.3 ± 3.1 @ 15.3 |
| Cube | 67.3 ± 9.0 @ 10 | 63.3 ± 6.1 @ 28.1 | 63.3 ± 4.6 @ 15.8 |
| Reacher | 72.0 ± 7.2 @ 30 | 74.7 ± 3.1 @ 22.3 | 74.0 ± 2.0 @ 9.3 |

Seed sets differ. TwoRoom fixed uses `{1,2,3}`, while its primary uses `{42,1,2,3,4}`; PushT primary/fixed use `{42,1,2,3,4}`, but best-elite uses `{42,1,2}`. Cube and Reacher primary/fixed/best-elite use `{42,1,2}`. The updated captions disclose these denominators and do not present differences between unmatched marginal means as fully paired effects. Exact shared-seed contrasts and bootstrap intervals are in `audit/nonbeta_paired_contrasts.csv`.

The alternative stopping rows were similarly regenerated from exact groups. The fixed-radius single-seed stability rows have logged mean depth 30 at all three thresholds. No-EMA TwoRoom depth is 16.43346. These are iteration counts, not measured end-to-end runtime savings.

## Coverage intervention

All selected means reproduce, including hole e3/e5 online-minus-frozen `+18.8` and online-minus-sham `+9.6/+7.2`. The old table had additional small dispersion errors beyond the population/sample distinction: e5 frozen printed 3.9 versus population SD 3.7947; matched online printed 6.6 versus 6.7646; full sham printed 5.2 versus 4.9960. All are now computed consistently from the arrays.

The first four columns have five seeds `{42,7,123,5,99}`; the **released anchor has three seeds `{42,7,123}`**, not five. The revised table includes an explicit R row. Corrected sample SDs are:

| Arm | Hole e3 | Hole e5 | Matched random-drop e2 | Full e2 | Released anchor |
|---|---:|---:|---:|---:|---:|
| Frozen | 37.2 ± 6.1 | 44.0 ± 4.2 | 37.2 ± 6.9 | 70.8 ± 3.6 | 75.3 ± 8.1 |
| Online | 56.0 ± 3.2 | 62.8 ± 8.8 | 34.8 ± 7.6 | 76.4 ± 4.8 | 74.0 ± 7.2 |
| Sham | 46.4 ± 3.6 | 55.6 ± 7.1 | 38.0 ± 6.3 | 80.8 ± 5.6 | — |

Recovery denominators use the separate volume-matched random-drop e3/e5 frozen cells, respectively 87.2 and 83.2, yielding 37.6% and 47.959% (48.0%). The table's “matched” column is the **success-matched e2** checkpoint; it is not the recovery denominator. Scripts compute and store these ratios directly.

A related prose issue was sent to the root editor: the claimed uniformly positive range among low-baseline no-hole cells was incorrect. Full e1 improves +9.6, random-drop e1 +6.8, but random-drop e2 is -2.4. The +5.6 full-e2 effect has baseline 70.8 and does not belong to the 25–37 baseline range. The separate first-sample online replication has not been recovered in this pass and is not mixed into these tables.

## TD-MPC2 transfer

The current recoverable complete replication battery has **four evaluation seeds `{2,3,4,5}`, 30 episodes per seed**, for each of 19 tasks and each of fixed depths 3/6/9/12 and halt epsilon 0.003. The halt cap is 8. The initial broad grouping by `mode=fixed-6` inadvertently included 19 seed-1 calibration records; these are now explicitly excluded by filename and seed. The final numbers below, and the regenerated manuscript table, use only the complete matched four-seed battery.

- Mean retained return across tasks: **98.94387321387418%** (98.9%).
- Worst retained return: **96.10272331122559%** (96.1%, humanoid-walk).
- Mean used depth across tasks: **3.7878140350877194** (3.8).
- The earlier `98.7% / worst 95% / depth 3.9` headline was not reproduced by this recovered battery.

Each task's fixed reference is selected by highest mean over its four seeds, among the four fixed depths; it is selected on the evaluation data. Retention is `mean(halt)/mean(selected fixed)`, and the summary averages these 19 ratios equally. It is not the mean of per-seed ratios. `audit/nonbeta_td_transfer.csv` includes all task means, sample SDs, selected depths, paired deltas and paired intervals. `audit/nonbeta_inputs.csv` includes every selected raw filename, SHA-256 and recorded checkpoint path. The table does not claim independent training seeds or a held-out tuning protocol.

## Separate 2 × 2 factorial

The original 20 e3 factorial logs were recovered from the cloud archive and all validate as 50-episode result arrays. Sample-SD cell summaries are:

| Arm | Fixed | Adaptive |
|---|---:|---:|
| Frozen | 37.2 ± 6.1 | 33.2 ± 4.1 |
| Online | 55.2 ± 4.1 | 51.6 ± 6.5 |

For seeds `{42,7,123,5,99}`, paired interactions are `{-6,-4,+4,0,+8}` pp. Mean is +0.4; sample SD 5.7271; 100,000-resample paired percentile bootstrap with seed 20260915 gives **95% CI [-4.0,+4.8] pp**. This is compatible with both positive and negative interactions and does not establish equivalence or orthogonality. TTT main effect is +18.2; adaptive main effect -3.8.

The factorial fixed-online mean 55.2 and coverage mean 56.0 come from distinct log files. Frozen episode bit strings match exactly for every seed across the two sets. Online bit strings differ for every seed, even seed 5 where the success means happen to agree. Both sets log the same goal-region filter and the same update counts for corresponding seeds. Thus there is **no evidence here for an invented protocol difference**: the archives establish separate outcomes under the same visible settings, while exact checkpoint hashes, software identity and RNG states remain incomplete. Preserve the two run sets separately.

Reproducible source and outputs: `scripts/nonbeta_factorial.py`, `audit/nonbeta_factorial_inputs.csv`, `audit/nonbeta_factorial_groups.csv`, `audit/nonbeta_factorial_pairs.csv`, `audit/nonbeta_factorial_coverage_comparison.csv`, and `audit/nonbeta_factorial_statistics.json`.

## Remaining evidence boundaries

- The earlier DINO cap-50, seeds 42/7/123 raw battery was not found here. The released `dinowm_wall_pusht/` logs are a distinct cap-30, seeds 1–5 battery. The root editor independently owns its replacement and interpretation. `wall_ensK5` is a fixed-depth ensemble variant, not an epistemic-aware stopping rule.
- The usual LeWM stopping JSONL records contain `first_elite`, `final_elite`, and `steps_used`, without every intermediate elite cost. They are insufficient by themselves to recompute the old per-solve regret table's minimum-over-trajectory and normalized regret values. No fresh verification of those numbers is claimed.
- Raw success-array agreement verifies logged arithmetic; it does not alone prove dataset exclusion, checkpoint identity, simulator correctness, or the honesty of an unseen experiment.

## Implemented changes and reproduction

Only the five delegated table blocks were changed in `main.tex`: `tab:controller_main`, `tab:stopping`, `tab:adaptation_main`, `tab:online`, `app:tdmpc2`. Their previous text is preserved in Git history. The root editor owns the other prose, factorial table, DINO material, and final PDF compilation/visual validation.

From the paper checkout:

```bash
python scripts/nonbeta_tables.py --lewm-logs /path/to/qz2_v2_logs \
  --td-logs /path/to/tdmpc2_kiti_logs30 --out-dir audit
python scripts/nonbeta_factorial.py --factorial-logs /path/to/regret2x2 \
  --coverage-logs /path/to/qz2_v2_logs --out-dir audit
```

The first command emits regenerated table TeX and all statistics. Adding `--manuscript main.tex --write` replaces exactly the five table blocks; omit it while other editors are changing prose or layout.
