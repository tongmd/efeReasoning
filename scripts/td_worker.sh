#!/bin/bash
# td_worker.sh <GPU> <queuefile> — lines: NAME|ARGS...
# Env: TDMPC2_REPO (upstream tdmpc2 checkout), TDMPC2_VENV (venv from
# tdmpc2/setup_venv.sh), EXP_HOME (logs/status scratch dir).
GPU=$1; Q=$2
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TDMPC2_REPO=${TDMPC2_REPO:-$HOME/tdmpc2}
TDMPC2_VENV=${TDMPC2_VENV:-$HOME/tdmpc2_venv}
EXP_HOME=${EXP_HOME:-$HOME/exp}
L=$EXP_HOME/logs
export MUJOCO_GL=egl WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$GPU
cd $TDMPC2_REPO
while IFS="|" read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  if grep -q "return_mean" $L/td_$NAME.jsonl 2>/dev/null; then continue; fi
  $TDMPC2_VENV/bin/python $SCRIPT_DIR/../tdmpc2/eval_battery.py $ARGS --output $L/td_$NAME.jsonl > $L/td_$NAME.log 2>&1
  echo "TD_${NAME}_DONE" >> $EXP_HOME/status.log
done < $Q
echo "TDWORKER_$(basename $Q)_DONE" >> $EXP_HOME/status.log
