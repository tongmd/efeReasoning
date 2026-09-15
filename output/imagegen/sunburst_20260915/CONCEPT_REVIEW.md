# Independent conceptual-figure review

Each candidate below was visually inspected with `view_image` and compared with the current paper and its figure prompt. Scores are editorial assessments, not a quantitative validation metric. Acceptance requires a score of at least 9/10 and no unresolved scientific or arrow-direction error. Per-asset JSON files include the reviewed candidate's SHA-256 so later versions cannot inherit an earlier image's approval accidentally.

| Candidate | Score | Decision | Main finding |
|---|---:|---|---|
| `candidates/teaser_v1.png` | 9.2 | Accept | Correct cost sign, frozen weights, cost-based stopping, β=0 clarification, and conceptual footer. |
| `candidates/pipeline_v3.png` | 9.5 | Accept | Compact labels, correct Next observation feedback, preserved refit-before-stall and separate adaptation. |
| `candidates/roles_v2.png` | 9.5 | Accept | Qualified penalty benefit, primary β=0 note, and surrogate/conceptual footer are all present. |
| `candidates/blindspot_v1.png` | 9.5 | Accept | Three separate qualitative scales, correct cost/success divergence, and explicit aggregate-only diagnostic limitation. |

**Final fidelity disposition:** all four candidates listed above pass. The previously rejected `roles_v1.png` scored 7.8; its SHA-bound review remains in `roles_v1_review.json` and must not be mistaken for the accepted v2. The corrected compact pipeline v3 is the selected version; v1 remains an accepted fallback. These are conceptual illustrations: the review establishes consistency with the paper's method and scoped findings, not accuracy of any newly measured dataset.

## Teaser

The visible score is goal distance minus β times disagreement, with an EFE-inspired-surrogate label. The primary β=0 note prevents readers from interpreting disagreement as necessary for stopping. The frozen model is explicitly labeled “Weights fixed.” Yes leads to Act and No returns to candidate refinement. There is no horizontal absolute-cost threshold, invented performance number, or learning arrow.

The return arrow ends at the scorer rather than the model's action-input port. This is an acceptable abstraction of repeated model-backed rescoring in a teaser; the detailed pipeline explicitly represents the repeated prediction loop. The amber action arrow and slight background tint do not impair readability or scientific interpretation. No revision is required.

## Pipeline

Every main arrow has the correct direction: sampling → imagination → elite selection → action-distribution refit → stall/cap test. No returns to sampling; Yes executes the first action block, and the next observation returns to the image input. Refitting occurs before the decision, matching the implementation.

The lower panel is explicitly a separate coverage-adaptation experiment. It distinguishes correct online target pairing from shuffled online targets, includes replay and anchoring, and states that a frozen control makes zero updates. No update arrow enters the frozen planner above. The measurement strip correctly says dataset-sampled starts rather than held-out behavioral evaluation. The primary β=0 cost-trace note is explicit.

Two nonblocking observations: the encoder-fixed note is positioned close to the frozen-control badge and would group slightly better beneath “Predictor-only update”; the smallest secondary labels should be checked at the figure's final PDF width. Neither changes the clear zero-update instruction or the current acceptance decision.

Print-scale check completed: the ICLR template specifies 5.5 inches of text width. At that width, this 1536×1024 image is approximately 3.67 inches high. A temporary 792×528 resampling, corresponding to 144 dpi at this physical size, was inspected. Primary labels and arrows remain readable; some explanatory text is approximately 5–6 pt and the figure uses substantial vertical space. Acceptance stands. `prompts/pipeline_v2.txt` supplies an optional 2.5:1 redesign with shorter labels and the same causal/control-flow distinctions. The candidate and final image files were not changed by the print-scale inspection.

The optional `pipeline_v2.png` was subsequently inspected. Its shorter labels improve readability and its scientific flow remains correct, but the top feedback label visibly says **“Nert observation”**. An enlarged inspection crop confirms the misspelling. V2 scores 8.8 and requires that word to be changed to **“Next observation”** before selection. `prompts/pipeline_v3.txt` requests only this exact correction. The selected accepted pipeline remains v1 until the corrected candidate is inspected. V2 also remains 1536×1024 rather than the requested 2.5:1 aspect ratio; it therefore occupies the same height at the same paper width. Its larger labels may permit a smaller inclusion width, but no page-height saving is claimed from the image dimensions alone.

## Roles

The first candidate rendered the negative-weight conclusion as “Improves success in the tested frozen-model regime.” That wording was broader than the audited results and contradicted the observed harm under strong penalties. It replaced the deliberately qualified prompt wording. This was a substantive scientific error, not a decorative preference.

The first candidate also omitted the primary β=0 note and the common footer defining the surrogate and marking the image conceptual. The panel drawings and typography were otherwise strong and were preserved by the focused correction.

The corrected `candidates/roles_v2.png` was independently viewed. Panel (b) now reads “Small gains in some cells; strong penalties can hurt”; panel (c) includes “Primary rule: β = 0”; the shared footer gives the correct-minus-sign formula and identifies the uncalibrated proxy and conceptual/no-measured-values status. The diamond now says “Stall or cap?” and its branches correctly read “No: refine” and “Yes: act”. All required scientific corrections are present and readable. **V2 is accepted at 9.5/10.**

## Blindspot

Cost, success, and disagreement occupy separate qualitative lanes, preventing a false shared measurement scale. The common guide is labeled “Schematic success peak.” After it, cost continues downward, task success can decline, and aggregate disagreement trends upward with small nonmonotonic variations. No stop decision implies the planner can observe success while planning.

The figure explicitly states that falling cost does not certify rising success and that aggregate disagreement is not a reliable per-instance alarm. It contains no numeric ticks, measured depth, performance magnitude, confidence band, or empirical-data claim. “Conceptual illustration; no measured values” is visible. No revision is required.

## Files

Structured current reviews: `teaser_review.json`, `pipeline_review.json`, `roles_review.json`, and `blindspot_review.json` in this directory. `roles_v1_review.json` preserves the rejected version and `roles_v2_review.json` records the accepted replacement. Figure files were not modified by the reviewer; no image API or drawing script was used. The pipeline print inspection only resampled an unchanged candidate into a temporary review copy.

## Final pipeline v3 disposition

`pipeline_v3.png` was directly viewed after the targeted edit. The feedback label now correctly says **Next observation**. All other method content and arrows remain intact: refit precedes the stop decision; No returns to sampling, Yes proceeds to action, and observed state returns to encoding. The minus sign, primary β=0 clarification, frozen predictor, separate adaptation condition, zero-update control, dataset-sampled measurement strip, and conceptual footer are preserved. **V3 is accepted at 9.5/10 and selected for the final paper.** `pipeline_review.json` and `pipeline_v3_review.json` bind this decision to the actual v3 hash. The canvas remains 1536×1024; final width and page fit are handled by the editor.
