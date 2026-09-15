# Statistical legacy redraw review

Completed: all six figures have a visually accepted candidate at or above9/10. Every reported candidate was actually opened with view_image and compared with its original or previous reviewed version plus the original numeric reference. This reviewer did not generate images, draw charts in scripts, edit the manuscript, or change data.

The score is a visual scientific-content gate, not proof of pixel-identical data preservation. Dense overlapping curves/points cannot all be independently counted from bitmaps, so exact hidden-mark fidelity remains unverified. Prompt instructions were never treated as proof that an output complied.

| Figure | Selected candidate | Score | Decision |
|---|---|---:|---|
| depth | `candidates/depth_v2.png` | 9.2 | Visual pass with stated limits |
| descent | `candidates/descent_v1.png` | 9.0 | Visual pass with stated limits |
| difficulty | `candidates/difficulty_v1.png` | 9.0 | Visual pass with stated limits |
| ladder | `candidates/ladder_v2.png` | 9.2 | Visual pass with stated limits |
| pareto | `candidates/pareto_v1.png` | 9.0 | Visual pass with stated limits |
| normalized_beta | `candidates/normalized_beta_v5.png` | 9.3 | Visual pass with stated limits |

## depth

- Reacher EFE-signal marker restored to the correct diagonal X.
- Fixed-depth series recolored by environment while adaptive categories remain black and distinct.
- Direct original-v2 comparison shows no new visible point, line or uncertainty omission; original compact four-panel structure retained.

Rejected earlier `candidates/depth_v1.png`: 8.3/10. Reacher upper-right EFE-signal X marker changed to a filled square, altering the method identity.; PushT/Cube/Reacher fixed-depth series remain blue despite the requested environment palette.; Other visible vertices and main errorbars are broadly retained.


## descent

- Early upward excursions, distinctive nonmonotone bends and visible red halt markers align with the original.
- Step30 overlapping halt stack remains; axes and normalization are preserved.
- Typography and spacing improve without an obvious visible data omission.


## difficulty

- Both cap-coded scatter series, low outliers, cap30 horizontal accumulation and regression directions/locations are retained.
- Displayed r=.37/.29 retained; neutral initial-cost wording replaces causal difficulty title.
- Input matching raw files contain64 cap30 and58 cap50 observations; all overlapping points cannot be individually counted from the bitmap alone.


## ladder

- Both panels consistently restore blue circles=beta0, green squares=beta-10.
- The two released-anchor stars in each panel retain their distinct original identities and relative vertical order.
- Reversed log axes, visible measured checkpoint connections and uncertainty bars match the original without the v1 series swap.

Rejected earlier `candidates/ladder_v1.png`: 5.5/10. TwoRoom source β=0 blue-circle trajectory is still blue but the new legend assigns blue squares to β=-10; gray β=0 follows the source β=-10 path. This swaps scientific series identity.; Both TwoRoom released anchors are blue rather than retaining the distinct β=0/β=-10 identities.; Use original source for retry; preserve original blue/green method colors to avoid remapping ambiguity.


## pareto

- Four panels and eight method categories retained; distinctive threshold paths, fixed-depth references and black primary stars agree visibly.
- Visible errorbars and major extreme operating points show no obvious omission or new envelope.
- Method colors remain method-coded; title accents identify environments.


## normalized_beta

- Actually viewed v5 against v4 and the original/recorded numeric reference: all four panels retain seven mean markers and six connecting segments each.
- All four colored beta-zero graphical uncertainty bars and their caps have been removed; gray beta-zero guides and mean markers remain.
- The four baseline uncertainty annotations are exact: TwoRoom90.00±2.83%, PushT88.40±4.96%, Cube63.33±4.99%, Reacher72.00±5.89%.
- Seven ordered categorical x ticks, shared0-100 y scales, environment identity and PushT(+1)=0 remain visible.
- Uncertainty is intentionally retained numerically rather than through inaccurate cap geometry; the caption must state this presentation change.

Rejected earlier `candidates/normalized_beta_v1.png`: 8.0/10. Environment color remapping is correctly identified and all four curves/PushT zero endpoint remain.; Beta-zero Cube/Reacher errorbars are shortened or displaced: intervals that overlap in the original are visibly separated in v1.; Source intervals are Cube[58.344457,68.322210], Reacher[66.112159,77.887841]; restore endpoints exactly.; Some marker centers show small apparent drift relative to y ticks; lock all28 means in the retry.

Rejected earlier `candidates/normalized_beta_v2.png`: 8.3/10. Color and curve identity are retained, but the beta-zero teal Reacher lower cap is still absent.; Read-only color-run inspection confirms the teal upper cap and mean but no broad teal lower cap; the violet cap remains above its own mean.; Required Cube/Reacher overlap of2.210051pp is not faithfully restored; a focused local bar repair is required.

Rejected earlier `candidates/normalized_beta_v3.png`: 8.5/10. The local retry still does not restore the teal lower cap at its required66.112159 coordinate; it is visually merged or displaced near the violet upper-cap level.; Thus the original2.210051pp overlap remains unfaithful, despite a broadly preserved four-curve trend.; Root authorized a2x2 separate-environment layout for v4 to remove interval occlusion while preserving all28 means and8 endpoints.

Rejected earlier `candidates/normalized_beta_v4.png`: 8.6/10. Four-panel separation successfully makes all28 mean markers and all four environment identities visible.; The TwoRoom beta-zero errorbar remains visibly too long, about plus/minus4.3-4.5pp instead of the required2.8284pp; root independently confirmed the same issue.; Root authorized replacing all four graphical beta-zero bars with exact mean-plus/minus-SD text annotations while retaining all means and uncertainty information.


## Required caption treatment for normalized beta

The final v5 uses an authorized2×2 layout and replaces graphical baseline SD bars with exact per-panel mean±SD annotations. All28 mean vertices remain. State this explicitly in the caption; do not call the final image an error-bar plot. The numerical annotations are90.00±2.83%,88.40±4.96%,63.33±4.99%,72.00±5.89% for TwoRoom,PushT,Cube,Reacher. Nonzero doses retain the original single-seed measurements.

Read-only reference values and original source hashes are in `STAT_LEGACY_REFERENCE.json` and `STAT_LEGACY_REVIEW.json`. The retry prompt files preserve the correction history.
