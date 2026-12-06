#!/bin/bash
# Build the DINO-WM job queue backing the paper's three DINO-WM claims. Run ON kiti.
#
# Because cem_halt logs an env eval every iteration (eval_every=1), one
# fixed-depth run yields the whole success-vs-depth curve. The Wall
# peak-and-decline claim therefore needs one run per seed, not a depth sweep.
#
# Claims and the jobs that back them:
#   Fig.12 / Sec.6.1  Wall fixed-depth peak 0.56+-0.02 -> 0.31+-0.07 "in every
#                     seed"            -> wall fixed 30, seeds 1..5
#   Fig.12            ensemble-mean objective blunts the collapse without
#                     stopping earlier -> wall fixed 30 K=5 beta=0, seeds 1..5
#   Fig.12            cost-internal halting finds no stall, lands at budget
#                                      -> wall halt eps in {3e-3,1e-2}, seeds 1..5
#   Sec.5 transfer    PushT halting matches full budget at ~half the iterations
#                                      -> pusht fixed 30 + halt {3e-3,1e-2}, seeds 1..5
set -uo pipefail

EXP=${EXP:-$HOME/dinowm_run}
Q=$EXP/queue_dwm
JOBS=$Q/jobs.txt
SEEDS=${SEEDS:-"1 2 3 4 5"}
NEV=${NEV:-50}
MAXD=${MAXD:-30}

mkdir -p "$Q/claims" "$EXP/logs_dwm"
: > "$JOBS"

for s in $SEEDS; do
  # --- Wall: the blind-spot replication ---
  echo "wall_fixed${MAXD}_s${s}|wall fixed $MAXD $s $NEV" >> "$JOBS"
  echo "wall_ensK5_s${s}|wall fixed $MAXD $s $NEV planner.K=5 planner.beta=0.0" >> "$JOBS"
  for e in 3e-3 1e-2; do
    echo "wall_halt${e}_s${s}|wall halt $e $s $NEV" >> "$JOBS"
  done
  # --- PushT: the depth-transfer claim ---
  echo "pusht_fixed${MAXD}_s${s}|pusht fixed $MAXD $s $NEV" >> "$JOBS"
  for e in 3e-3 1e-2; do
    echo "pusht_halt${e}_s${s}|pusht halt $e $s $NEV" >> "$JOBS"
  done
done

echo "queue: $(wc -l < "$JOBS") jobs -> $JOBS"
awk -F'|' '{split($1,a,"_s"); print a[1]}' "$JOBS" | sort | uniq -c
