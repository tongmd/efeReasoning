#!/bin/bash
# qz-fudan driver: chains the TD-MPC2 completion waves.
#   Wave 1 (running): calib_* — per-task scale traces (fixed-6, beta=0, 3 eps)
#   Wave 2 (this script, auto): spreadnorm — bhat in {±0.3, ±1} x 19 tasks x 10 eps
#   Wave 3 (enqueued immediately): halting + fixed-depth eval-seed replication
# Queue: /root/efeexp/queue/jobs.txt (TAB-separated tag\tcmd, worker.sh per GPU)
Q=/root/efeexp/queue
L=/root/efeexp/logs
TASKS="walker-walk walker-run walker-stand cheetah-run quadruped-walk quadruped-run acrobot-swingup finger-turn-hard finger-spin fish-swim hopper-hop hopper-stand humanoid-walk humanoid-run pendulum-swingup reacher-easy reacher-hard cup-catch cartpole-swingup-sparse dog-walk"
ENVSTR="export TDMPC2_ROOT=/root/tdmpc2/tdmpc2 MUJOCO_GL=osmesa WANDB_MODE=disabled;"
PY=/root/tdmpc2_venv/bin/python
EB=/root/efeexp/tdmpc2/eval_battery.py

enq() { # enq <tag> <cmd...>  — skip if queued or done
  local TAG=$1; shift
  grep -q "^${TAG}	" $Q/jobs.txt 2>/dev/null && return
  grep -q "^${TAG}	" $Q/done.txt 2>/dev/null && return
  printf "%s\t%s\n" "$TAG" "$*" >> $Q/jobs.txt
}

# ---- Wave 3 now: halting + fixed-depth replication at eval seeds 2,3
# (paper tab:tdmpc2 is currently eval-seed 1 only; this makes it 3-seed)
for S in 2 3; do
  for T in $TASKS; do
    CK=/root/tdmpc2_ckpts/dmcontrol/$T-1.pt
    enq "halt3e3_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --halt-eps 3e-3 --episodes 10 --seed $S --output $L/td_halt3e3_${T}_s${S}.jsonl"
    for D in 3 6 9 12; do
      enq "fix${D}_${T}_s${S}" "$ENVSTR $PY $EB --task $T --checkpoint $CK --iterations $D --episodes 10 --seed $S --output $L/td_fix${D}_${T}_s${S}.jsonl"
    done
  done
done

# ---- Wave 2 gate: wait until all 20 calib jobs have rc=0, then calibrate.
while true; do
  NOK=$(awk -F'\t' '$1 ~ /^calib_/ && $2 == 0' $Q/done.txt 2>/dev/null | wc -l)
  NBAD=$(awk -F'\t' '$1 ~ /^calib_/ && $2 != 0' $Q/done.txt 2>/dev/null | wc -l)
  [ "$NOK" -ge 20 ] && break
  if [ "$NBAD" -gt 0 ]; then echo "CALIB_FAILURES=$NBAD" >> $Q/driver.log; fi
  sleep 60
done
python3 /root/efeexp/scripts/calibrate_spreadnorm.py $L $Q/jobs.txt >> $Q/driver.log 2>&1
echo "SPREADNORM_ENQUEUED $(date +%H:%M)" >> $Q/driver.log

# ---- dog-walk weak-model replication at bhat=-1 (paper: 117.2% single arm)
# calibrate_spreadnorm covers bh m1 at eval seed 1; add eval seeds 2,3 for it.
SCALE_LINE=$(grep "dog-walk:" $Q/driver.log | tail -1)
echo "dogwalk scale: $SCALE_LINE" >> $Q/driver.log
SCALE=$(echo "$SCALE_LINE" | grep -oE "scale=[0-9.]+" | cut -d= -f2)
if [ -n "$SCALE" ]; then
  RAW=$(python3 -c "print(-1.0 * $SCALE)")
  for S in 2 3; do
    enq "sp_dog-walk_bhm1_s${S}" "$ENVSTR $PY $EB --task dog-walk --checkpoint /root/tdmpc2_ckpts/dmcontrol/dog-walk-1.pt --iterations 6 --beta $RAW --episodes 10 --seed $S --output $L/td_sp_dog-walk_bhm1_s${S}.jsonl"
  done
  echo "DOGWALK_SEEDS_ENQUEUED raw=$RAW" >> $Q/driver.log
fi
echo "DRIVER_DONE $(date +%H:%M)" >> $Q/driver.log
