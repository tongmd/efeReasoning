#!/usr/bin/env python3
"""Emit the 30-episode spread-normalized dose-response jobs (arm A of the
TD-MPC2 supplement table) as `name|args` lines for scripts/kiti_wave30_pool.sh.

The beta passed to eval_battery.py is not the reported bhat: bhat is normalized
per task by that task's candidate-value spread, so each task has its own raw
beta. Those calibrated values are not recomputed here -- they are read back out
of the recovered 10-episode logs in results/tdmpc2/, which record the raw beta
actually used. That keeps the 30-episode rerun on the same calibration as the
original wave, so only the episode count changes.

Depth is --iterations 6 to match td_calib (beta=0, same depth), because the
table is a ratio of the two.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

BHATS = ("m1", "m03", "p03", "p1")


def last_row(path):
    row = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                pass
    return row


def calibrated_betas(logdir):
    """task -> bhat -> raw beta, from the existing td_sp_* logs."""
    beta = collections.defaultdict(dict)
    pat = re.compile(r"td_sp_(.+)_bh(m1|m03|p03|p1)(?:_s\d+)?\.jsonl$")
    for path in glob.glob(os.path.join(logdir, "td_sp_*.jsonl")):
        m = pat.match(os.path.basename(path))
        if not m:
            continue
        row = last_row(path)
        if row and row.get("beta") is not None:
            # every seed of a (task, bhat) shares one calibrated beta
            beta[m.group(1)][m.group(2)] = row["beta"]
    return beta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="results/tdmpc2",
                   help="directory holding the recovered td_sp_* logs")
    p.add_argument("--ckpt-dir", default="/home/zhangtong/tdmpc2_ckpts/dmcontrol")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    beta = calibrated_betas(args.logdir)
    if not beta:
        sys.exit(f"no td_sp_* logs found under {args.logdir}")

    n = 0
    for task in sorted(beta):
        for bh in BHATS:
            b = beta[task].get(bh)
            if b is None:
                print(f"warning: no calibrated beta for {task} bh{bh}", file=sys.stderr)
                continue
            ckpt = os.path.join(args.ckpt_dir, f"{task}-1.pt")
            print(f"sp30_{task}_bh{bh}|--task {task} --checkpoint {ckpt} "
                  f"--iterations {args.iterations} --beta {b:g} "
                  f"--episodes {args.episodes} --seed {args.seed}")
            n += 1
    print(f"{n} jobs across {len(beta)} tasks", file=sys.stderr)


if __name__ == "__main__":
    main()
