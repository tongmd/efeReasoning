# Paper Claim Audit Report

**Date**: 2026-09-15  
**Auditor**: Fresh independent Codex sub-agent; `fork_turns=none`; requested `gpt-5.5` with `xhigh` reasoning; no Claude or external service calls.  
**Paper**: Knowing When to Stop Thinking: A Dissection of Expected Free Energy as a Test-Time Compute Controller for Latent World-Model Planning  
**Overall verdict**: WARN

The load-bearing quantitative claims checked in the frozen source match regenerated evidence artifacts. I found no current numeric mismatch in the checked beta-grid, TD-MPC2 transfer, DINO-WM cap-30, coverage-adaptation, factorial, or per-solve manifest claims. The remaining WARN items are scope-limited evidence items: the TD-MPC2 spread-normalized columns are incomplete/unequal across doses, and several non-beta appendices are explicitly descriptive or source-to-artifact checked rather than fully raw-rebuilt.

## Claims verified

- Checked claims: 11 load-bearing claim groups.
- Status counts: {'exact_match': 2, 'rounding_ok': 7, 'scope_limited': 2}.
- Material numeric mismatches in checked current source: 0.
- Corrected issues observed: seed-count table, DINO cap-50 wording, TD-MPC2 main-row summary, per-solve normalizer/manifest.

## Issues found

### WARN: TD-MPC2 spread-normalized appendix remains incomplete across doses

- **Location**: `main.tex:892` and table text at `main.tex:896-904`.
- **Paper says**: unequal task subsets prevent a direct dose-response comparison, and the table reports task counts 2, 10, 11, and 10.
- **Evidence**: the inline `\reviewcomment{...}` records that the same 19 tasks should be finished at every dose before treating the table as cross-family replication. The marker is hidden in the default clean PDF unless `\ReviewBuild` is defined (`main.tex:19-23`).
- **Status**: scope_limited.
- **Fix**: either keep the current source caveat and avoid paired cross-family dose-response claims, or complete the missing cells before making that stronger claim.

### Scope-limited: per-solve cost-regret table is qualified but was not independently rebuilt from trajectory logs here

- **Location**: `main.tex:699-723` and `main.tex:730-736`.
- **Paper says**: complete trajectories only; all calls counted regardless of episode outcome; normalized row excludes zero denominators; 663 calls have full traces; 404 are endpoint-only/missing for this table; 8 calls have zero denominators.
- **Status**: scope_limited.
- **Audit note**: this resolves the earlier normalization/conditioning concern in source text. I did not independently rebuild the per-solve trajectory table from raw trajectory logs in this pass.

## Checked claim groups

| ID | Location | Status | Evidence |
|---|---|---:|---|
| P001 | `main.tex:82` | exact_match | 3,200/3,200 base cells; 100 per env/beta in `INTEGRITY_RECOMPUTE.json` |
| P002 | `main.tex:176-183` | rounding_ok | Beta means/deltas match `audit/beta_stats.json`; PushT collapse ratio 10.5428 |
| P003 | `main.tex:191` | rounding_ok | Reported paired Student-t intervals match `audit/beta_stats.json`; not treated as bootstrap CIs |
| P004 | `main.tex:184` | rounding_ok | TD summary 98.9439% retained, worst 96.1027%, depth 3.7878 |
| P005 | `main.tex:294-296` | rounding_ok | DINO Wall peak depth 11, mean 0.576, final 0.356, decline 38.2% |
| P006 | `sections/page_fit_appendix.tex:28` | exact_match | Beta caption matches 100 seeds/cell, 50 episodes/run, Student-t interval convention |
| P007 | `sections/page_fit_appendix.tex:35` | rounding_ok | DINO caption matches recovered five-seed cap-30 evidence |
| P008 | `main.tex:214-226`, `main.tex:750-769` | rounding_ok | Coverage-adaptation values match regenerated nonbeta table/stat artifacts for checked cells |
| P009 | `main.tex:640-645` | rounding_ok | Interaction reported with paired bootstrap CI and distinct run-set caveat |
| P010 | `main.tex:699-723`, `main.tex:730-736` | scope_limited | Per-solve regret normalization/conditioning caveat and trace manifest now present |
| P011 | `main.tex:892`, `main.tex:896-904` | scope_limited | Incomplete spread-normalized TD-MPC2 columns are explicitly caveated; inline review comment is hidden in default clean PDF |

## Corrected issues

- The earlier configuration-table conflict is corrected: current `main.tex:82` says 100 dose-response seeds per cell.
- The DINO-WM Wall text is corrected from unrecovered cap-50 wording to recovered cap-30 values: current `main.tex:294-296` and `sections/page_fit_appendix.tex:35` match `audit/dinowm_stats.json:391-396`.
- The TD-MPC2 main-row summary now matches `audit/nonbeta_statistics.json:19-21`: current `main.tex:184` says 98.9%, worst 96.1%, mean depth 3.8.
- The per-solve regret text now defines denominator handling and reports the complete/missing trace manifest at `main.tex:699-736`.

## Scope limits

This was a fresh independent Codex sub-agent audit with `fork_turns=none`, requested `gpt-5.5`/`xhigh`, and no Claude or external service calls. Non-beta evidence was checked through regenerated audit JSON/CSV/table artifacts and selected line-by-line claims; the beta grid received the strongest independent recompute from raw logs, configs, queue/status provenance, and a rerun of the Overleaf audit script.
