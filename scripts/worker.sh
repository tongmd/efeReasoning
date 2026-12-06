#!/bin/bash
# worker.sh <GPU> <queuefile> [waitmarker]
GPU=$1; Q=$2; WAIT=$3
[ -n "$WAIT" ] && while ! grep -q "$WAIT" /root/exp/status.log 2>/dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=osmesa ADAPTIVE_LOG_STEPS=1
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
while IFS="|" read -r NAME CFG POL EXTRA; do
  [ -z "$NAME" ] && continue
  if grep -q "success_rate" $L/$NAME.log 2>/dev/null; then continue; fi
  if echo "$EXTRA" | grep -q cem_adaptive; then export ADAPTIVE_LOG=$L/$NAME.jsonl; rm -f $ADAPTIVE_LOG; else unset ADAPTIVE_LOG; fi
  python eval.py --config-name=$CFG policy=$POL $EXTRA > $L/$NAME.log 2>&1
  echo "RUN_${NAME}_DONE" >> /root/exp/status.log
done < $Q
echo "WORKER_$(basename $Q)_DONE" >> /root/exp/status.log
