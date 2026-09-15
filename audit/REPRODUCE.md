# Reproduce the checked manuscript

Python requires numpy, scipy, matplotlib, Pillow. LaTeX requires latexmk/pdflatex.
Raw evidence is in the dated Drive archive and the local `efe-audit-evidence-20260915` directory.
Pass actual paths; the scripts do not fetch or mutate remote systems.

```bash
python3 scripts/audit_beta_grid.py --logs EVIDENCE/tom/grid/logs --out audit --figures figures
python3 scripts/nonbeta_tables.py --lewm-logs EVIDENCE/nonbeta_raw/qz2_v2_logs --td-logs EVIDENCE/nonbeta_raw/tdmpc2_kiti_logs30 --out-dir audit
python3 scripts/audit_dinowm.py --raw CODE/results/dinowm_wall_pusht --out audit --figures figures
python3 scripts/nonbeta_factorial.py --factorial-logs EVIDENCE/nonbeta_raw/regret2x2 --coverage-logs EVIDENCE/nonbeta_raw/qz2_v2_logs --out-dir audit
python3 scripts/audit_cost_regret.py --raw EVIDENCE/nonbeta_raw/qz2_v2_logs --manifest audit/nonbeta_inputs.csv --out audit/cost_regret.json
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

`main.tex` is the clean manuscript. `review.tex` enables internal review notes and historical visual comparisons.
The paper source keeps archived auxiliary experiments distinct from the specifically re-aggregated batteries.
