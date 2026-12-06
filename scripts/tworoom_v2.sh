#!/bin/bash
export CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
export ADAPTIVE_LOG=$L/tworoom_adaCost.jsonl; rm -f $ADAPTIVE_LOG
python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive > $L/tworoom_adaCost.log 2>&1
export ADAPTIVE_LOG=$L/tworoom_adaEFE.jsonl; rm -f $ADAPTIVE_LOG
python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive solver.halt_signal=efe > $L/tworoom_adaEFE.log 2>&1
echo "GRID_tworoom_v2_DONE" >> /root/exp/status.log
