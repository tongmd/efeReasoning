#!/bin/bash
# Resilient 30-episode wave runner for kiti. Empirically verifies each candidate
# GPU can COMPLETE a real eval before committing the wave to it (this box has
# GPUs 3,4,6,7 in a broken NVML state that fails torch.cuda.is_available()
# intermittently), retries per-job cuda-init flakes, and sweeps until dry.
set -uo pipefail
E=$HOME/efeexp; L=$E/logs30; Q=$E/queue30
REPO=$HOME/tdmpc2; PY=$HOME/venvs/tdmpc2/bin/python
EB=$HOME/tongLab/efeReasoning/tdmpc2/eval_battery.py
CKDIR=$HOME/tdmpc2_ckpts/dmcontrol
MAXTRY=4
mkdir -p "$L" "$Q"

# stop any prior workers
pkill -f "logs30" 2>/dev/null; pkill -f "eval_battery.py" 2>/dev/null; sleep 3

# 1) candidate GPUs: <1GB used AND not in nvidia-smi error list
ERRIDX=$(nvidia-smi 2>&1 | grep -oE 'GPU[0-9]+:' | grep -oE '[0-9]+' | tr '\n' ' ')
CAND=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null \
       | awk -F', ' '$2+0<1000{print $1}')
echo "nvml-error GPUs: ${ERRIDX:-none}"
echo "low-mem candidates: $(echo $CAND | tr '\n' ' ')"

# 2) verify each candidate completes a real 1-episode eval
WORK=""
for G in $CAND; do
  echo " $ERRIDX " | grep -q " $G " && { echo "  GPU $G: in nvml-error list, skip"; continue; }
  T=/tmp/gpucheck_$G.jsonl; rm -f "$T"
  cd "$REPO" && MUJOCO_GL=egl WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$G \
    "$PY" "$EB" --task cheetah-run --checkpoint "$CKDIR/cheetah-run-1.pt" \
    --iterations 3 --episodes 1 --seed 99 --output "$T" >/dev/null 2>&1
  if grep -q return_mean "$T" 2>/dev/null; then echo "  GPU $G: OK"; WORK="$WORK $G"; else echo "  GPU $G: FAILS real eval, skip"; fi
  rm -f "$T"
done
WORK=$(echo $WORK | xargs)
echo "WORKING GPUs: ${WORK:-NONE}"
[ -n "$WORK" ] || { echo "FATAL: no working GPU"; exit 1; }
NG=$(echo $WORK | wc -w)

# 3) build todo (jobs still lacking return_mean), split across working GPUs
rm -f $Q/part_* $Q/todo.txt
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  grep -q return_mean "$L/td_$NAME.jsonl" 2>/dev/null || printf '%s|%s\n' "$NAME" "$ARGS"
done < $Q/jobs.txt > $Q/todo.txt
echo "todo: $(wc -l < $Q/todo.txt) / $(wc -l < $Q/jobs.txt)"
split -n l/$NG -d $Q/todo.txt $Q/part_

# 4) launch one retry-wrapped worker per working GPU
i=0
for G in $WORK; do
  P=$(printf "%s/part_%02d" "$Q" "$i"); i=$((i+1))
  [ -f "$P" ] || continue
  setsid nohup bash -c '
    G='"$G"'; P='"$P"'; L='"$L"'; REPO='"$REPO"'; PY="'"$PY"'"; EB="'"$EB"'"; E='"$E"'; MAXTRY='"$MAXTRY"'
    while IFS="|" read -r NAME ARGS; do
      [ -z "$NAME" ] && continue
      OUT=$L/td_$NAME.jsonl
      grep -q return_mean "$OUT" 2>/dev/null && continue
      t=0
      while [ $t -lt $MAXTRY ]; do
        t=$((t+1))
        cd "$REPO" && MUJOCO_GL=egl WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$G \
          "$PY" "$EB" $ARGS --output "$OUT" > $L/td_$NAME.log 2>&1
        grep -q return_mean "$OUT" 2>/dev/null && break
        sleep 3
      done
      grep -q return_mean "$OUT" 2>/dev/null && echo "$NAME rc=0 try=$t" >> $E/status30.log || echo "$NAME FAILED_${MAXTRY}x" >> $E/status30.log
    done < "$P"
    echo "WORKER_${G}_DONE" >> $E/status30.log
  ' > /dev/null 2>&1 &
  echo "  worker GPU $G <- $(wc -l < "$P") jobs"
done
echo "LAUNCHED on:${WORK}"
