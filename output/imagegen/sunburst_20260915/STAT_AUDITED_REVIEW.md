# Statistical Figure Image-Edit Review

**Generated**: 2026-09-15T15:38:54.980148+00:00
**Reviewer**: independent local Codex sub-agent; no image generation/API calls; no local plotting/redrawing
**Verdict**: PASS_ACCEPT_ALL

All three Sunburst statistical candidates pass the acceptance gate: score at least 9 and no numeric, curve-shape, CI, axis, legend, or data-subsetting errors observed.

## Candidate decisions

| Figure | Candidate | Score | Decision | Main finding |
|---|---|---:|---|---|
| beta_main | `beta_main_v1.png` | 9.2 | accept | All four environment series are present in panel A with the audited 8-dose ordering and symlog spacing. |
| dino | `dino_v1.png` | 9.3 | accept | PushT fixed-depth trajectory, halt1e-2 marker near depth 26.436, and halt3e-3 marker near depth 28.712 are preserved at success 0.852. |
| beta_full | `beta_full_v1.png` | 9.1 | accept | Panels A/B preserve the 32 beta means and 28 paired differences with the same curve ordering, CIs, symlog ticks, and environment colors. |

## Beta figure checks

- Checked against `audit/beta_stats.json` and `prompts/beta_main.json` / `prompts/beta_full.json`.
- Required coverage: all 32 beta mean cells and all 28 paired differences.
- Dose axis: symlog with `-50, -20, -10, -3, 0, 3, 10, 50`; difference panel uses beta=0 as the zero reference and does not plot beta=0 points.
- Panel A intervals: mean ± SEM from n=100 seeds. Panel B intervals: unadjusted two-sided paired Student-t CI, df=99.
- Positive Holm survivors after all 28 contrasts: `PushT -3`, `Reacher -50`, `Reacher -20`, `Cube -20`, `Cube -10`.
- `beta_full_v1.png` also preserves the rerun SD/binomial-reference panel and collapse ratios/CIs: TwoRoom 1.75×, PushT 10.54×, Reacher 1.60×, Cube 1.24×.

## DINO/Wall checks

- Checked against `audit/dinowm_stats.json` and `prompts/dino.json`: Wall peak at depth 11 with mean 0.576; final depth-30 mean 0.356; relative decline 38.2%.
- Wall summary markers preserved: fixed30 0.356 at depth 30; halt1e-2 0.364 at mean depth 29.04; halt3e-3 0.356 at mean depth 29.792; fixed K=5 0.508 at depth 30.
- PushT summary markers preserved: fixed30 0.852 at depth 30; halt1e-2 0.852 at mean depth 26.436; halt3e-3 0.852 at mean depth 28.712.

## Correction prompts

No `_v2.txt` correction prompts were written because all three candidates passed and no data errors were found.
