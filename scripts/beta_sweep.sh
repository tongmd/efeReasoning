#!/bin/bash
# usage: beta_sweep.sh <GPU> <config-name> <policy>  — waits for story-A grid marker then sweeps beta
GPU=$1; CFG=$2; POL=$3
while ! grep -q "GRID_${CFG}_DONE\|GRID_${CFG}_v2_DONE" /root/exp/status.log 2>/dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=${MUJOCO_GL:-osmesa}
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
for B in -50 -10 10 50; do
  python eval.py --config-name=$CFG policy=$POL evaluator=efe evaluator.beta=$B > $L/${CFG}_beta${B}.log 2>&1
done
echo "BETA_${CFG}_DONE" >> /root/exp/status.log
