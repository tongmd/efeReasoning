#!/bin/bash
# 30-episode TD-MPC2 re-run wave. Run ON kiti.
#
# Why: every log in the wave that reproduces the paper's TD-MPC2 tables was run
# with --episodes 10 (td_calib with 3), but main.tex tab:tdmpc2-dose and the
# supplement both state 30 episodes per run. This wave regenerates the whole
# TD-MPC2 grid at 30 episodes so the stated protocol and the numbers agree, and
# restores td_halt1e2/td_halt3e2 at seeds 4,5 so tab:eps is 4-seed again.
#
# Writes to $EXP/logs30 — never overwrites the recovered 10-episode logs, which
# stay the provenance for the currently-published numbers until this wave is
# verified and the tables are updated.
set -uo pipefail

EXP=${EXP:-$HOME/efeexp}
L=$EXP/logs30
Q=$EXP/queue30
CKDIR=${CKDIR:-$HOME/tdmpc2_ckpts/dmcontrol}
REPO=${REPO:-$HOME/tdmpc2}
EB=${EB:-$HOME/tongLab/efeReasoning/tdmpc2/eval_battery.py}
VENV=${VENV:-$HOME/venvs/tdmpc2}
EPISODES=30
CALIB_EPISODES=30

mkdir -p "$L" "$Q"
PY=$VENV/bin/python
[ -x "$PY" ] || PY=$(command -v python3)

echo "python: $PY"
"$PY" -c "import torch,mujoco,dm_control;print('deps OK, cuda',torch.cuda.is_available())" || {
  echo "FATAL: venv missing deps. Build with tongLab/efeReasoning/tdmpc2/setup_venv.sh"; exit 1; }

TASKS=$(ls "$CKDIR"/*.pt 2>/dev/null | xargs -n1 basename | sed 's/-1\.pt$//' \
        | grep -v cartpole-swingup-sparse)
NT=$(echo "$TASKS" | grep -c .)
echo "tasks: $NT"
[ "$NT" -ge 19 ] || { echo "FATAL: expected 19 tasks, found $NT"; exit 1; }

# Spread-normalized beta per task: reuse the calibration the original wave used,
# so the dose-response arm stays magnitude-matched the same way.
CAL=$HOME/tongLab/efeReasoning/scripts/calibrate_spreadnorm.py

: > "$Q/jobs.txt"
enq(){ printf '%s|%s\n' "$1" "$2" >> "$Q/jobs.txt"; }

for T in $TASKS; do
  CK=$CKDIR/$T-1.pt
  # (1) calib: beta=0 reference at depth 6
  enq "calib30_${T}" "--task $T --checkpoint $CK --iterations 6 --episodes $CALIB_EPISODES --seed 1"
  # (2) fixed depths + halt thresholds, seeds 2-5
  for S in 2 3 4 5; do
    for D in 3 6 9 12; do
      enq "fix${D}30_${T}_s${S}" "--task $T --checkpoint $CK --iterations $D --episodes $EPISODES --seed $S"
    done
    for E in 3e-3 1e-2 3e-2; do
      TAG=$(echo "$E" | tr -d '-')
      enq "halt${TAG}30_${T}_s${S}" "--task $T --checkpoint $CK --halt-eps $E --episodes $EPISODES --seed $S"
    done
  done
done
echo "enqueued: $(wc -l < "$Q/jobs.txt") jobs (calib + fix + halt)"
echo "NOTE: td_sp dose-response arm is enqueued separately by qz_sp30.sh after"
echo "      calib30 lands, since its beta depends on the calibrated spread."

# split across idle GPUs and launch workers
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null \
        | awk -F', ' '$2+0 < 1000 {print $1}' | tr '\n' ' ')}
echo "idle GPUs: $GPUS"
[ -n "$GPUS" ] || { echo "FATAL: no idle GPU"; exit 1; }

NG=$(echo $GPUS | wc -w)
split -n l/$NG -d "$Q/jobs.txt" "$Q/part_"
i=0
for G in $GPUS; do
  P=$(printf "%s/part_%02d" "$Q" "$i")
  [ -f "$P" ] || { i=$((i+1)); continue; }
  MUJOCO_GL=egl WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$G \
  nohup bash -c '
    while IFS="|" read -r NAME ARGS; do
      [ -z "$NAME" ] && continue
      OUT='"$L"'/td_$NAME.jsonl
      grep -q return_mean "$OUT" 2>/dev/null && continue
      cd '"$REPO"' && '"$PY"' '"$EB"' $ARGS --output "$OUT" > '"$L"'/td_$NAME.log 2>&1
      echo "$NAME rc=$?" >> '"$EXP"'/status30.log
    done < '"$P"'
    echo "WORKER_'"$G"'_DONE" >> '"$EXP"'/status30.log
  ' > /dev/null 2>&1 &
  echo "  worker on GPU $G <- $(wc -l < "$P") jobs"
  i=$((i+1))
done
echo "LAUNCHED. progress: wc -l $EXP/status30.log ; logs in $L"
