#!/bin/bash
# Env: LEWM_HOME (le-wm checkout).
LEWM_HOME=${LEWM_HOME:-$HOME/le-wm}
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
cd $LEWM_HOME && source .venv/bin/activate
run(){ echo "##### $1 #####"; shift; python eval.py --config-name=tworoom policy=tworooms/lewm eval.num_eval=2 evaluator=efe evaluator.beta=0 "$@" 2>&1 | grep -E "success_rate|iters mean|Error" | tail -3; }
run "v2 patience=999 == fixed30" solver=cem_adaptive solver.patience=999
run "v2 cost+EMA default" solver=cem_adaptive
run "v2 halt_signal=efe" solver=cem_adaptive solver.halt_signal=efe
echo "V2_SANITY_RC=$?"
