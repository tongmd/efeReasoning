#!/bin/bash
# Final wave: per-task bitwise degeneracy verification (validates instrumented
# planner == upstream _plan exactly; reviewers' reproducibility checkbox).
Q=/root/efeexp/queue
L=/root/efeexp/logs
TASKS="walker-walk walker-run walker-stand cheetah-run quadruped-walk quadruped-run acrobot-swingup finger-turn-hard finger-spin fish-swim hopper-hop hopper-stand humanoid-walk humanoid-run pendulum-swingup reacher-easy reacher-hard cup-catch dog-walk"
ENVSTR="export TDMPC2_ROOT=/root/tdmpc2/tdmpc2 MUJOCO_GL=osmesa WANDB_MODE=disabled;"
PY=/root/tdmpc2_venv/bin/python
EB=/root/efeexp/tdmpc2/eval_battery.py
enq() {
  local TAG=$1; shift
  grep -q "^${TAG}	" $Q/jobs.txt 2>/dev/null && return
  grep -q "^${TAG}	" $Q/done.txt 2>/dev/null && return
  printf "%s\t%s\n" "$TAG" "$*" >> $Q/jobs.txt
}
for T in $TASKS; do
  CK=/root/tdmpc2_ckpts/dmcontrol/$T-1.pt
  enq "vdeg_${T}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --verify-degeneracy --episodes 1 --seed 1 --output $L/td_vdeg_${T}.jsonl"
done
echo "queued=$(wc -l < $Q/jobs.txt)"
