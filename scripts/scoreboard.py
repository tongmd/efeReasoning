#!/usr/bin/env python
"""Scoreboard: scan $EXP_HOME/logs for success_rate + mean iters."""
import glob
import json
import os
import re
import sys

EXP_HOME = os.environ.get("EXP_HOME", os.path.expanduser("~/exp"))

pats = sys.argv[1:] or ["*"]
rows = []
for pat in pats:
    for p in sorted(glob.glob(f"{EXP_HOME}/logs/{pat}.log")):
        txt = open(p, errors="ignore").read()
        m = re.search(r"success_rate.: (\d+\.?\d*)", txt)
        if not m:
            continue
        name = os.path.basename(p)[:-4]
        it = ""
        jp = p[:-4] + ".jsonl"
        if os.path.exists(jp):
            rws = [json.loads(l) for l in open(jp)]
            if rws:
                it = "%.1f" % (sum(r["steps_used"] for r in rws) / len(rws))
        rows.append((name, m.group(1), it))
print("%-28s %6s %6s" % ("run", "succ", "iters"))
for n, s, i in rows:
    print("%-28s %6s %6s" % (n, s, i))
