#!/bin/bash
# usage: grid_env.sh <GPU> <config-name> <policy>
GPU=$1; CFG=$2; POL=$3
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=${MUJOCO_GL:-osmesa}
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
for N in 3 5 10 30; do
  python eval.py --config-name=$CFG policy=$POL evaluator=efe evaluator.beta=0 solver=cem solver.n_steps=$N > $L/${CFG}_fixed$N.log 2>&1
done
export ADAPTIVE_LOG=/root/exp/logs/${CFG}_adaCost.jsonl; rm -f $ADAPTIVE_LOG
python eval.py --config-name=$CFG policy=$POL evaluator=efe evaluator.beta=0 solver=cem_adaptive > $L/${CFG}_adaCost.log 2>&1
export ADAPTIVE_LOG=/root/exp/logs/${CFG}_adaEFE.jsonl; rm -f $ADAPTIVE_LOG
python eval.py --config-name=$CFG policy=$POL evaluator=efe evaluator.beta=0 solver=cem_adaptive solver.halt_signal=efe > $L/${CFG}_adaEFE.log 2>&1
echo "GRID_${CFG}_DONE" >> /root/exp/status.log
