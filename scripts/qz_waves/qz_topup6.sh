#!/bin/bash
# Top-up wave 6: fixed-depth baselines at eval seeds 4,5 (needed to normalize
# the wave-5 halt3e3 seeds 4,5 runs into %-of-best-fixed).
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
for S in 4 5; do
  for T in $TASKS; do
    CK=/root/tdmpc2_ckpts/dmcontrol/$T-1.pt
    for D in 3 6 9 12; do
      enq "fix${D}_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --iterations $D --episodes 10 --seed $S --output $L/td_fix${D}_${T}_s${S}.jsonl"
    done
  done
done
echo "queued_after=$(wc -l < $Q/jobs.txt)"
