# Visual-first conceptual figure review

Reviewed by direct inspection of the actual candidates with `view_image`, not by reading prompts alone. Temporary review copies were composited onto white where necessary and resampled to 792 pixels wide, representing the paper's 5.5-inch width at 144 dpi. Candidate files were not changed. The main criterion is the user's request: intuitive pictures with very few words, alongside correct methodology.

| Candidate | Visible English words | Budget | Score | Disposition |
|---|---:|---:|---:|---|
| teaser v2 | 5 | 12 | 9.3 | Accept: opaque background, duplicate label removed |
| pipeline v1 | 13 | 24 | 9.2 | Accept |
| roles v2 | 3 | 10 | 9.5 | Accept: opaque background |
| blindspot v1 | 4 | 8 | 9.6 | Accept |

All four use drawings rather than text cards. None has a long explanatory footer or paragraph inside the image. The small mathematical labels are excluded from the English-word counts. Scientific limitations must be carried by the captions in `CAPTION_RECOMMENDATIONS.md`.

## Teaser

The pictorial sequence now works: a physical task scene becomes ghost trajectories under a locked model, followed by candidate concentration, a cost-progress gate, and one action. The return arrow enters candidate imagination, not model-weight learning. Broad and narrow distributions communicate CEM refinement without prose. The drawing remains intuitive at paper width.

The actual PNG has alpha extrema 0–255. Its background appears black in the available image viewer, obscuring navy labels and arrows. An inspection-only white composite shows that the artwork itself is clean. Request an opaque-white export through the authorized image model. Remove the redundant “Stall?” above the cost icon while retaining the same word in the diamond. No other visual redesign is warranted. Prompt: `prompts/teaser_v2.txt`.

The map paths need not be physically perfect trajectories: they are explicitly imagined candidate futures. No rejection is based on schematic wall geometry. The meaningful distinction—fixed model, changing candidate plans—is visible.

## Pipeline

The full method is denser than the teaser but remains visual: task tiles, latent grids, locks, action clouds, elite highlighting, distribution refitting, and a small isolated adaptation strip. Only 13 one-word labels remain. At the paper-width inspection size the main arrows and labels are readable, and the lower rows remain identifiable as matched transition pairs versus shuffled target pairing.

The scientific order is correct: select → refit → stop decision. One branch continues sampling; another acts in the environment and returns to observation. Both encoder and predictor are locked in the main loop. The lower online/sham update operates on its own predictor symbol, combines replay, and has a separate frozen reference; no update arrow reaches the main locked model. β=0 is visible by the stopping gate. This satisfies the intuitive-low-text goal and is accepted at 9.2.

The small cost icon and gate are adjacent rather than joined by an extra line; surrounding branches make the control relation sufficiently clear. The caption should explain that online and sham are alternative experimental arms, because adding that explanation inside the drawing would recreate the original text overload.

## Roles

The geometric comparison is especially effective. The same broad and tight terminal-spread choices are shown twice. Reward selects the broad bundle and penalize selects the tight bundle. Selection rings do not falsely certify success, and neither panel declares that penalties universally help. The third group shows repeated action-distribution concentration, a cost plateau, a stop bar, and an outgoing action. β=0 distinguishes halting from disagreement preference. Only Reward, Penalize, and Halt appear as words.

Like the teaser, this actual PNG has a transparent background and appears black in the available viewer. On an inspection-only white composite it is fully legible and merits 9.5 for content and usability. Request only an opaque-white background with all geometry preserved. Prompt: `prompts/roles_v2.txt`. Do not otherwise redesign this strong comparison.

## Blindspot

Only Cost, Success, Spread, and Refinement remain. The cost keeps decreasing after the common guide while success declines, and spread trends upward with a mild reversal. Independent lanes prevent mixed units from being read on one shared quantitative scale. No numeric ticks or invented performance values are present. The contrast is clear at paper width, with no title, callout, warning icon, or textual conclusion needed. Accepted at 9.6.

The caption remains responsible for identifying a schematic, retrospective peak and an aggregate disagreement trend rather than a reliable per-instance detector. Those qualifications should not be reinserted into the image.

## Structured records

`teaser_review.json`, `pipeline_review.json`, `roles_review.json`, and `blindspot_review.json` bind each assessment to its candidate SHA-256 and record dimensions, opacity, word counts, and scientific checks. The opaque teaser v2 and roles v2 have now been directly inspected and accepted; their v1 reviews remain separately archived. No image API calls, drawing scripts, figure-file mutations, or TeX edits were made during this review.

## Final opaque-version check

Direct inspection of `teaser_v2.png` and `roles_v2.png` confirms RGB images with opaque near-white backgrounds; both retain 1983×793 dimensions. Teaser now contains exactly five English words and only one “Stall?” inside the gate. The map-to-imagination-to-refinement-to-action sequence, fixed-model lock, score minus sign, and candidate-refinement loop remain intact. Roles retains exactly Reward, Penalize, Halt plus the three correct beta signs, with broad versus tight preference and separate cost-progress halting. No extra prose or performance claim was introduced. All four current candidates are accepted: teaser v2 (9.3), pipeline v1 (9.2), roles v2 (9.5), blindspot v1 (9.6). Current `*_review.json` files point to these exact accepted asset hashes.
