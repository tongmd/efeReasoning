# Captions for the visual-first concept redraws

The image word lists are intentionally short. Scientific scope stays in these captions instead of adding explanatory paragraphs to the figures. No TeX was edited by this prompt-preparation task.

| Figure | Exact allowed English labels | Maximum words | Planned words |
|---|---|---:|---:|
| Teaser | Observe; Imagine; Refine; Stall?; Act | 12 | 5 |
| Pipeline | Observe; Encode; Sample; Imagine; Select; Refit; Stop?; Act; Online; Sham; Replay; Update; Frozen | 24 | 13 |
| Roles | Reward; Penalize; Halt | 10 | 3 |
| Blindspot | Cost; Success; Spread; Refinement | 8 | 4 |

Optional mathematical marks are specified separately in each prompt. Do not add titles, yes/no prose, caveat footers, or labels beyond these lists.

## Teaser

**Frozen-model planning.** Candidate action plans generate imagined futures; low-cost elites refit the action distribution before a cost-stall or budget decision. The loop changes candidates, while model parameters remain fixed (lock). The primary stopping rule uses β=0 and does not require disagreement. Schematic; no measured values.

## Pipeline

**Planning and the separate adaptation experiment.** The main loop encodes observations, samples and scores plans, selects elites, refits the proposal, then either refines again or executes an action block. Locks mark fixed model parameters. The lower experiment updates only the predictor using online transitions, replay, and anchoring; sham shuffles online target pairs, and the frozen control makes zero updates. Primary stopping uses only elite-cost progress. Schematic; no measured values.

## Roles

**Candidate preference and compute allocation are different choices.** Positive β rewards terminal rollout spread and negative β penalizes it; highlighted bundles indicate selection, not success. The tested rewards generally harm control, while penalties have small benefits in some cells and harm in others. Cost-only halting (β=0) changes refinement depth without requiring the spread signal. Disagreement is an uncalibrated surrogate. Schematic; no measured values.

## Blindspot

**A conceptual over-optimization signature.** Past the retrospectively identified success peak (dashed), model cost can continue falling while task success declines. The three lanes have different, unspecified scales; “Spread” denotes aggregate disagreement, which is not a reliable per-instance alarm. The guide is not an observable stopping threshold. Schematic; no measured values.

## Visual references and redesign priorities

Historical references are under `output/imagegen/sunburst_20260915/final/`: `teaser.png`, `pipeline.png`, `roles.png`, `blindspot.png`. They were read for scientific subject matter only. Execute the new prompts through the **generate endpoint without reference images**, avoiding inheritance of the text-heavy composition. The new prompts are `output/imagegen/visual_first_20260916/prompts/{teaser,pipeline,roles,blindspot}.txt`; all request a wide 2.5:1 composition.

Teaser uses an actual tiny navigation scene and predicted action paths. Pipeline uses unboxed latent grids, action distributions, trajectory bundles, a lock, and a small separate adaptation strip. Roles compares broad and narrow terminal rollout bundles under a sign reversal without treating either as guaranteed success. Blindspot retains three independent qualitative axes with only four labels. All four eliminate the large text-card layout, long caveats, and headline prose.
