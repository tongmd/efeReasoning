#!/bin/bash
# Env: LEWM_HOME (le-wm checkout).
LEWM_HOME=${LEWM_HOME:-$HOME/le-wm}
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
cd $LEWM_HOME && source .venv/bin/activate
for BETA in 0 10 50; do
  echo "##### EFE_FULL beta=$BETA K=4 START $(date +%H:%M) #####"
  python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=$BETA 2>&1 | grep -E "success_rate" | tail -1
  echo "##### EFE_FULL beta=$BETA DONE #####"
done
echo "SUITE_RC=$?"
