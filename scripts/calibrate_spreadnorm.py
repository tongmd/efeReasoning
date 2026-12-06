#!/usr/bin/env python3
"""Derive per-task raw beta from beta-hat via spread normalization, and emit
the spreadnorm wave of queue jobs.

Definition (paper App. 'Normalizing across planner families'):
    raw_beta(task, bhat) = bhat * candidate_value_spread / epistemic_scale
with both scales taken at ITERATION 1 (before MPPI contraction), averaged
over all plan calls of the calibration run (fixed depth 6, beta=0, 3 eps).

Usage: calibrate_spreadnorm.py <logdir> <queue_jobs.txt>
Reads  <logdir>/td_calib_<task>.jsonl, appends jobs to the queue file.
"""
import glob
import json
import os
import sys

BHATS = [-1.0, -0.3, 0.3, 1.0]
EPISODES = 10
CKPT = "/root/tdmpc2_ckpts/dmcontrol/{task}-1.pt"
CMD = ("export TDMPC2_ROOT=/root/tdmpc2/tdmpc2 MUJOCO_GL=osmesa WANDB_MODE=disabled; "
       "/root/tdmpc2_venv/bin/python /root/efeexp/tdmpc2/eval_battery.py "
       "--task {task} --checkpoint {ckpt} --iterations 6 --beta {beta:.6g} "
       "--episodes {eps} --seed 1 --output /root/efeexp/logs/td_sp_{task}_bh{tag}.jsonl")

logdir, jobsfile = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(logdir, "td_calib_*.jsonl"))):
    with open(f) as fh:
        last = None
        for line in fh:
            line = line.strip()
            if line:
                last = json.loads(line)
    if last is None:
        continue
    task = last["task"]
    spread = last.get("cand_value_std_trace_mean") or []
    epi = last.get("cand_epi_trace_mean") or []
    if not spread or not epi or epi[0] <= 0:
        print(f"SKIP {task}: missing scale traces", file=sys.stderr)
        continue
    scale = spread[0] / epi[0]
    rows.append((task, spread[0], epi[0], scale))

seen = set()
if os.path.exists(jobsfile):
    with open(jobsfile) as fh:
        seen = {l.split("\t")[0] for l in fh if l.strip()}
done = set()
donef = os.path.join(os.path.dirname(jobsfile), "done.txt")
if os.path.exists(donef):
    with open(donef) as fh:
        done = {l.split("\t")[0] for l in fh if l.strip()}

n = 0
with open(jobsfile, "a") as out:
    for task, sp, ep, scale in rows:
        for bh in BHATS:
            tag = f"{bh:+g}".replace("+", "p").replace("-", "m").replace(".", "")
            name = f"sp_{task}_bh{tag}"
            if name in seen or name in done:
                continue
            raw = bh * scale
            cmd = CMD.format(task=task, ckpt=CKPT.format(task=task), beta=raw,
                             eps=EPISODES, tag=tag)
            out.write(f"{name}\t{cmd}\n")
            n += 1
print(f"calibration: {len(rows)} tasks -> enqueued {n} spreadnorm jobs")
for task, sp, ep, scale in rows:
    print(f"  {task}: spread={sp:.3f} epi={ep:.4f} scale={scale:.2f}")
