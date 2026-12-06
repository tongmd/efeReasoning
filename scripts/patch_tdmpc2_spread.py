#!/usr/bin/env python3
"""Extend plan_instrumented.py + eval_battery.py with candidate-level scale
traces needed for spread-normalized beta-hat calibration on TD-MPC2.

Adds (all RNG-free, bitwise degeneracy preserved):
  last_plan_info['cand_value_std']  per-iteration std of value across ALL candidates
  last_plan_info['cand_epi_mean']   per-iteration mean of epistemic across ALL candidates
and the corresponding aggregated traces in the eval_battery output row.

Idempotent: skips if already patched.
"""
import sys

PI = "/root/efeexp/tdmpc2/plan_instrumented.py"
EB = "/root/efeexp/tdmpc2/eval_battery.py"

src = open(PI).read()
if "cand_value_std" in src:
    print("plan_instrumented.py: already patched")
else:
    old = """        max_iters = int(self.max_iterations) if self.max_iterations is not None else int(self.cfg.iterations)
        trace_val_mean, trace_val_max, trace_epi = [], [], []"""
    new = """        max_iters = int(self.max_iterations) if self.max_iterations is not None else int(self.cfg.iterations)
        trace_val_mean, trace_val_max, trace_epi = [], [], []
        trace_cand_std, trace_cand_epi = [], []  # <<< spread-calibration traces (RNG-free)"""
    assert src.count(old) == 1, "anchor1 not found"
    src = src.replace(old, new)

    old = """            trace_val_mean.append(float(elite_value.mean()))
            trace_val_max.append(float(elite_value.max()))
            trace_epi.append(float(epistemic[elite_idxs].mean()))"""
    new = """            trace_val_mean.append(float(elite_value.mean()))
            trace_val_max.append(float(elite_value.max()))
            trace_epi.append(float(epistemic[elite_idxs].mean()))
            trace_cand_std.append(float(value.std()))          # <<< all-candidate value spread
            trace_cand_epi.append(float(epistemic.nan_to_num(0).mean()))  # <<< all-candidate epistemic scale"""
    assert src.count(old) == 1, "anchor2 not found"
    src = src.replace(old, new)

    old = """            'epistemic_mean': trace_epi,          # Q-head std over elites
        }"""
    new = """            'epistemic_mean': trace_epi,          # Q-head std over elites
            'cand_value_std': trace_cand_std,     # all-candidate value spread per iter
            'cand_epi_mean': trace_cand_epi,      # all-candidate epistemic scale per iter
        }"""
    assert src.count(old) == 1, "anchor3 not found"
    src = src.replace(old, new)
    open(PI, "w").write(src)
    print("plan_instrumented.py: patched")

src = open(EB).read()
if "cand_std_traces" in src:
    print("eval_battery.py: already patched")
else:
    old = """    ep_returns, ep_successes = [], []
    halt_iters, epi_traces, val_traces = [], [], []"""
    new = """    ep_returns, ep_successes = [], []
    halt_iters, epi_traces, val_traces = [], [], []
    cand_std_traces, cand_epi_traces = [], []"""
    assert src.count(old) == 1, "anchor4 not found"
    src = src.replace(old, new)

    old = """            epi_traces.append(pi['epistemic_mean'])
            val_traces.append(pi['elite_value_mean'])"""
    new = """            epi_traces.append(pi['epistemic_mean'])
            val_traces.append(pi['elite_value_mean'])
            cand_std_traces.append(pi.get('cand_value_std', []))
            cand_epi_traces.append(pi.get('cand_epi_mean', []))"""
    assert src.count(old) == 1, "anchor5 not found"
    src = src.replace(old, new)

    old = """        'elite_value_trace_mean': trace_mean(val_traces),"""
    new = """        'elite_value_trace_mean': trace_mean(val_traces),
        'cand_value_std_trace_mean': trace_mean(cand_std_traces) if any(cand_std_traces) else [],
        'cand_epi_trace_mean': trace_mean(cand_epi_traces) if any(cand_epi_traces) else [],"""
    assert src.count(old) == 1, "anchor6 not found"
    src = src.replace(old, new)
    open(EB, "w").write(src)
    print("eval_battery.py: patched")
