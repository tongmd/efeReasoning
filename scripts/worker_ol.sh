#!/bin/bash
# worker_ol.sh <GPU> <queuefile> [waitmarker] — online-eval variant of worker.sh
GPU=$1; Q=$2; WAIT=$3
[ -n "$WAIT" ] && while ! grep -q "$WAIT" /root/exp/status.log 2>/dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=osmesa
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
while IFS="|" read -r NAME CFG POL EXTRA; do
  [ -z "$NAME" ] && continue
  if grep -q "success_rate" $L/$NAME.log 2>/dev/null; then continue; fi
  rm -f $L/$NAME.online.jsonl
  python eval_online.py --config-name=$CFG policy=$POL online.log_file=$L/$NAME.online.jsonl $EXTRA > $L/$NAME.log 2>&1
  echo "RUN_${NAME}_DONE" >> /root/exp/status.log
done < $Q
echo "WORKER_$(basename $Q)_DONE" >> /root/exp/status.log
