#!/bin/bash
# Coverage check + top-up: halt-eps {1e-2,3e-2} x seeds 2,3 + halt3e3 seeds 4,5.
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

# spreadnorm completeness
echo "sp_ok=$(awk -F'\t' '$1 ~ /^sp_/ && $2==0' $Q/done.txt | wc -l) (target 76+2 dogwalk seeds)"
echo "halt3e3_s23_ok=$(awk -F'\t' '$1 ~ /^halt3e3_.*_s[23]$/ && $2==0' $Q/done.txt | wc -l) (target 38)"
echo "fix_s23_ok=$(awk -F'\t' '$1 ~ /^fix[0-9]+_.*_s[23]$/ && $2==0' $Q/done.txt | wc -l) (target 152)"

# top-up wave 4: extra thresholds at seeds 2,3 (tab:tdmpc2 threshold rows)
for S in 2 3; do
  for T in $TASKS; do
    CK=/root/tdmpc2_ckpts/dmcontrol/$T-1.pt
    enq "halt1e2_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --halt-eps 1e-2 --episodes 10 --seed $S --output $L/td_halt1e2_${T}_s${S}.jsonl"
    enq "halt3e2_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --halt-eps 3e-2 --episodes 10 --seed $S --output $L/td_halt3e2_${T}_s${S}.jsonl"
  done
done
# top-up wave 5: primary threshold at seeds 4,5 (5-seed tab:tdmpc2 headline)
for S in 4 5; do
  for T in $TASKS; do
    CK=/root/tdmpc2_ckpts/dmcontrol/$T-1.pt
    enq "halt3e3_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --halt-eps 3e-3 --episodes 10 --seed $S --output $L/td_halt3e3_${T}_s${S}.jsonl"
  done
done
echo "queued_after_topup=$(wc -l < $Q/jobs.txt)"
