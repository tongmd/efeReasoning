# Concurrent Overleaf merge

Overleaf advanced to e912cd6 while the full redraw was being reviewed. That commit replaced two main illustration references and added alternate Sunburst assets, comparison PDFs, and provenance. All added files are retained in the merge.

The active main.tex references use the complete reviewed set in output/imagegen/sunburst_20260915/final/. The active pipeline explicitly places select/refit before the stall decision, matching the inspected solver; the alternate pipeline labels refitting only on the No branch. The retained variants remain available under figures/sunburst_20260915 and in sunburst_comparison.pdf.

The merged main.tex is byte-identical to the already compiled and visually checked full-redraw source. No numerical table or data-file changes were introduced by conflict resolution.
