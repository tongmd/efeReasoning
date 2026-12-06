#!/bin/bash
export MUJOCO_GL=osmesa
/root/exp/grid_env.sh 1 cube cube/lewm
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=osmesa
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
for B in -50 -10 10 50; do
  python eval.py --config-name=cube policy=cube/lewm evaluator=efe evaluator.beta=$B > $L/cube_beta${B}.log 2>&1
done
echo "BETA_cube_DONE" >> /root/exp/status.log
