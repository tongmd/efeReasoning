#!/bin/bash
while ! grep -q "GRID_tworoom_v2_DONE" /root/exp/status.log 2>/dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
for B in -50 -10; do
  python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=$B > $L/tworoom_beta${B}.log 2>&1
done
echo "BETA_tworoom_DONE" >> /root/exp/status.log
