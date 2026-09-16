# Statistical figure text simplification

Reviewed all nine final statistical PNGs directly with view_image on2026-09-16. This is a presentation-only pass after the prior data/figure checks. The bounded recommendation is **three local text edits**, not a redraw of every statistical figure. No API call, chart drawing, source-data change, or TeX edit was performed.

## Selected edits

| Figure | Necessary information retained | Redundant wording reduced |
|---|---|---|
| beta_main | Success(%), SEM, paired Δ and95%CI, β=0 reference, pp, all doses/numerals, four environment names | Short panel titles; one sharedWeightβ x-title instead of two long copies; abbreviated Δ y-label |
| beta_full | All four panels; SEM; paired95%CI; observed reruns vs binomial; SD(pp); bootstrap95%CI; exact ratio-of-means reference β=0/β=+50; all category/seed labels and ratio annotations | Short panel titles; one shared top-rowWeightβ x-title; SD(pp) replacesRun-levelSD(pp) |
| pareto | Eight distinct method categories and their symbol/color mapping; four environment headings; Success(%); all ticks, thresholds and measured paths | Shorter method names; one sharedMeanCEMiterations/solve x-title instead of four repeated long copies |

Exact text replacements are specified in `prompts/beta_main.txt`, `prompts/beta_full.txt`, and `prompts/pareto.txt`. The corresponding JSON files contain edit-target paths, source hashes and dimensions. Use only the exact model `gpt-image-2.5-sunburst` through the root-controlled edit request.

The three images are already accepted measured figures. The request therefore locks their plot interiors, axes, ticks, data marks, intervals, colors and canvas geometry. It changes letters in existing external title/label/legend regions only. The shared x-title uses the existing lower/inter-row text margin; it must not move or expand any plot rectangle.

## Six figures retained

| Figure | Decision and reason |
|---|---|
| depth | Keep. Its five legend entries distinguish genuinely different adaptive variants, including noEMA and cap50; stripping those qualifiers risks method confusion. The repeated shortCEM labels are lower priority than the selected three. |
| descent | Keep. The longer normalization label and Reacher/seed2 title identify what each example trace means; one title does not materially obstruct the plot. No request to regenerate dense trajectories for a marginal text reduction. |
| difficulty | Keep. Initialcost and allocateddepth labels are scientifically informative; cap30/cap50 and the two correlations are necessary distinctions, not explanatory prose. |
| dino | Keep. Fixeddepth versus two halting settings and fixedK=5 need their exact method keys. Meanelitecost/initialcost states an essential normalization. |
| ladder | Keep. β=0 versusβ=−10 and releasedcheckpoint keys are necessary. The reversedlogMSE description prevents reading the horizontal ordering backward. The axis text is longer because it encodes a real interpretation constraint. |
| normalized_beta | Keep. The four exactbaseline mean±SD annotations are the verified replacement for unreliable graphical errorbars, not decorative extra text. Keep90.00±2.83%,88.40±4.96%,63.33±4.99%,72.00±5.89% and all28 meanvertices. |

## Required checks after generation

1. Open each generated candidate and its exact final edit target, comparing actual pixels/geometry rather than assuming the prompt was obeyed.
2. Confirm all axis tick numerals, units, dose/category labels and ratio values are unchanged. Checkβ=0,β=+50,95%,±,pp and× carefully.
3. Confirm every original data point, curve bend, uncertaintybar/cap, band, reference line and legend sample symbol is retained with the same identity and coordinates. Inpareto, keep all eight categories and two differentstability entries.
4. Confirm the shared x-title does not move the plot rectangles or conceal/replace ticks. Do not use erased title space to enlarge the plots.
5. If a nominal text edit changes evidence, reject it and retain the previously checked image until a genuinely local correction is available. A concise prompt is not proof of measured-data fidelity.

The existing manuscript captions retain full explanations: unadjusted pairedStudentt intervals versus SEM, binomial reference as individual-run variability, and pairedbootstrap ratios of mean success. None of those inferential meanings is changed by abbreviated in-image wording.
