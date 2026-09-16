# Statistical text-simplification review

All three candidates were actually opened alongside their previous final input images. Each passes the visual scientific-content check; no correction prompt is needed. This review did not generate images,draw charts,editTeX,or modify data.

| Figure | Score | Decision |
|---|---:|---|
| beta_main_v1 | 9.4 | Visual pass with limits |
| beta_full_v1 | 9.3 | Visual pass with limits |
| pareto_v1 | 9.4 | Visual pass with limits |

## beta_main

- Actually opened the source and candidate: two plot interiors retain their relative geometry, visible curve vertices, small contrasts and uncertainty bars.
- Panel headings now read(a)Mean±SEM and(b)PairedΔ,95%CI; a singleWeightβ label replaces the repeated x titles.
- Success(%),β=0 reference,pp,all eight signed doses on each axis,and all four legend identities are retained.
- Output height differs by one pixel; no visible data reshaping was found, but pixel identity is not claimed.

## beta_full

- Actually opened the source and candidate: all four panels and their visible data/geometric relationships are retained.
- The six observed rerunSD circles and six gray binomial-reference crosses retain their category identities; the ratio panel retains1.75×,10.54×,1.60×,1.24×.
- 95%CI,SEM,SD(pp),β=0/β=+50,and the ratio-of-mean-success y-label remain; sharedWeightβ and shorter panel headings reduce repetition.
- Output width is one pixel smaller and height one pixel larger; this is not pixel-identical preservation, although no visible measurement shift or omission was found.

## pareto

- Actually opened the source and candidate: all four panels and the distinctive fixed/threshold operating-point paths retain their visible geometry.
- All eight method legend categories survive, with the same colors and sample symbols; fixed-radius versus self-calibrated stability remain distinct and the primary black star is not merged with coststall.
- Four repeated bottom labels become one sharedMeanCEMiterations/solve; every tick andSuccess(%) remain.
- Canvas dimensions match. Read-only region comparisons show small raster differences,so this is visual data preservation rather than an assertion of pixel-identical plot interiors.

## Fidelity limits

The request was text-only, but the image model did not produce byte/pixel-identical plot interiors. beta_main changes from2038×772 to2038×771; beta_full from1403×1121 to1402×1122; pareto stays1931×814. These tiny canvas/raster differences are disclosed. Direct viewing found no visible curve reshaping,interval change,point omission,category swap,or numeral alteration. Supplementary read-only pixel comparison for same-size pareto found mean absoluteRGB differences around1.8–2.5/255 inside the plot rectangles; that is a raster-similarity diagnostic,not a proof that every hidden datum is identical.

The shorter labels retain the essential scientific qualifiers and numeric units. Existing external captions continue to distinguishSEM from paired confidence intervals,observed rerun variability from binomial references,and ratio of means from mean of ratios.

Inputs/candidate hashes and actual-view flags are recorded in `STATS_REVIEW.json`; the supplementary comparison is in `STATS_PIXEL_COMPARISON.json`.
