> Retained concurrent two-figure variant from Overleaf commit e912cd6. The active, fully reviewed 13-asset redraw is under `output/imagegen/sunburst_20260915/`; these alternate images and comparison files are preserved for reference.

# Sunburst figure redraw

Requested model: `gpt-image-2.5-sunburst` through OpenLux, using the bundled imagegen CLI.

All current main conceptual/method figures were redrawn and integrated into the existing common manuscript source. Empirical/benchmark figure assets and scientific text remain byte-identical. `ASSET_INVENTORY.json` records the main/appendix classification and hashes. `PROVENANCE.json` records prompts, reference hashes, raw output hashes, exact model, and iteration history. All corrections used the image model; there are no scripted drawings, label overlays, crops, or manual arrow repairs.

The separate `sunburst_comparison.tex` at project root compiles original-above-model comparison pages. Build it with `latexmk -pdf sunburst_comparison.tex`. Existing `clean.tex`, `main.tex`, and `review.tex` all consume the accepted images. Existing historical comparison and redline source are retained.

`VISUAL_REVIEW.json` records accepted/rejected drafts and manuscript-scale inspection. `BUILD_VALIDATION.json` records fresh builds and the nine-page main-body check. No font, margin, or paragraph-spacing settings were changed.

Final accepted figures:
- `teaser_v1.png`
- `pipeline_v3.png`
