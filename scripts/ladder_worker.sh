#!/bin/bash
# ladder_worker.sh <GPU> <RUN=lewm_tw100|lewm_rc100> <EVALCFG=tworoom|reacher> <POLPREFIX>
# Scans for per-epoch ckpts, runs quality probe + beta evals on each ladder epoch.
# Env: LEWM_HOME (le-wm checkout), EXP_HOME (logs/status), STABLEWM_HOME (swm cache).
GPU=$1; RUN=$2; CFG=$3
LADDER="1 2 3 5 8 12 18 25 30"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
LEWM_HOME=${LEWM_HOME:-$HOME/le-wm}
EXP_HOME=${EXP_HOME:-$HOME/exp}
STABLEWM_HOME=${STABLEWM_HOME:-$HOME/.stable_worldmodel}
L=$EXP_HOME/logs
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=osmesa
cd $LEWM_HOME && source .venv/bin/activate
DSNAME=$( [ "$CFG" = reacher ] && echo dmc/reacher_random.h5 || echo tworoom.h5 )
while true; do
  NEW=0
  for E in $LADDER; do
    CK=$STABLEWM_HOME/checkpoints/$RUN/weights_epoch_$E.pt
    [ -f "$CK" ] || continue
    # quality probe
    if [ ! -f $L/probe_${RUN}_e$E.json ]; then
      python $SCRIPT_DIR/quality_probe.py --ckpt $CK --dataset $DSNAME --n-clips 512 --rollout-steps 5 > $L/probe_${RUN}_e$E.json 2> $L/probe_${RUN}_e$E.err && NEW=1
    fi
    for B in 0 -10; do
      TAG=$( [ "$B" = 0 ] && echo b0 || echo bneg10 )
      LOG=$L/lad_${RUN}_e${E}_${TAG}.log
      if ! grep -q success_rate $LOG 2>/dev/null; then
        python eval.py --config-name=$CFG policy=$RUN/weights_epoch_$E.pt evaluator=efe evaluator.beta=$B > $LOG 2>&1 && NEW=1
        echo "LADDER_${RUN}_e${E}_${TAG}_DONE" >> $EXP_HOME/status.log
      fi
    done
  done
  # exit when training finished and all ladder points done
  if grep -q "TRAIN-$RUN-EXIT" $L/train_$RUN.log 2>/dev/null && [ "$NEW" = 0 ]; then
    ALLDONE=1
    for E in $LADDER; do
      CK=$STABLEWM_HOME/checkpoints/$RUN/weights_epoch_$E.pt
      [ -f "$CK" ] && { grep -q success_rate $L/lad_${RUN}_e${E}_b0.log 2>/dev/null || ALLDONE=0; }
    done
    [ "$ALLDONE" = 1 ] && break
  fi
  sleep 600
done
echo "LADDERWORKER_${RUN}_DONE" >> $EXP_HOME/status.log
