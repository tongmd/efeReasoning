#!/bin/bash
# Shared-queue worker pool for the 30-episode TD-MPC2 wave. Run ON kiti.
#
# Replaces the static split in kiti_wave30_run.sh, where each worker owned a
# pre-assigned partition. Static partitions cannot absorb a new GPU mid-wave
# without two workers racing on the same job and the same output file. Here every
# worker draws from one queue and claims each job with mkdir, which is atomic on
# a local filesystem, so workers can be added or killed at any time.
#
# GPU selection is empirical, not advisory. On kiti nvidia-smi reports NVML
# handle errors for GPUs 3 and 4 that both pass CUDA init and complete real
# evals, while GPUs 6 and 7 look healthy and fail CUDA init outright. Free-memory
# filtering also has to exclude the GPUs held by root's vLLM engines. So each
# candidate must allocate on the device and hold enough free VRAM before it earns
# a worker.
#
# Idempotent: a job whose .jsonl already has return_mean is skipped, so this can
# run alongside or after the original workers without redoing finished work.
set -uo pipefail

EXP=${EXP:-$HOME/efeexp}
L=$EXP/logs30
Q=$EXP/queue30
CLAIM=$Q/claims
JOBS=$Q/jobs.txt
REPO=${REPO:-$HOME/tdmpc2}
EB=${EB:-$HOME/tongLab/efeReasoning/tdmpc2/eval_battery.py}
VENV=${VENV:-$HOME/venvs/tdmpc2}
MAXTRY=${MAXTRY:-4}
MIN_FREE_GIB=${MIN_FREE_GIB:-8}

PY=$VENV/bin/python
[ -x "$PY" ] || { echo "FATAL: no python at $PY"; exit 1; }
[ -f "$JOBS" ] || { echo "FATAL: no queue at $JOBS (run kiti_wave30.sh first)"; exit 1; }
[ -f "$EB" ] || { echo "FATAL: no eval script at $EB"; exit 1; }
mkdir -p "$L" "$CLAIM"

# Reconcile the queue against what is actually on disk, then pre-claim it.
#
# A job is finished iff its .jsonl carries return_mean; the status log is only a
# convenience record. Those two can disagree: killing a worker between the eval's
# write and its status append leaves a complete run that no status line mentions,
# so every progress count omits it and a later pool re-runs it and overwrites a
# valid result. Trust the .jsonl and backfill the status line.
pre=0; recovered=0
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  grep -q return_mean "$L/td_$NAME.jsonl" 2>/dev/null || continue
  mkdir "$CLAIM/$NAME" 2>/dev/null && pre=$((pre+1))
  if ! grep -q "^$NAME rc=" "$EXP/status30.log" 2>/dev/null; then
    echo "$NAME rc=0 try=1 gpu=reconciled" >> "$EXP/status30.log"
    recovered=$((recovered+1))
  fi
done < "$JOBS"
echo "pre-claimed $pre already-complete jobs ($recovered had no status line)"

# The mirror case: a claim with neither a live process nor a complete .jsonl is a
# job that was claimed and then killed. Its claim blocks every future worker, so
# the job silently never runs. Release those.
released=0
for c in "$CLAIM"/*; do
  [ -d "$c" ] || continue
  NAME=$(basename "$c")
  grep -q return_mean "$L/td_$NAME.jsonl" 2>/dev/null && continue
  pgrep -af eval_battery.py 2>/dev/null | grep -q "td_$NAME\.jsonl" && continue
  rmdir "$c" 2>/dev/null && released=$((released+1))
done
echo "released $released stale claims (killed mid-run, now re-runnable)"

# Empirical GPU probe: allocate on the device and check real free VRAM.
CANDIDATES=${GPUS:-0 1 2 3 4 5 6 7}
USABLE=""
for g in $CANDIDATES; do
  res=$(CUDA_VISIBLE_DEVICES=$g timeout 120 "$PY" -c "
import torch
x=torch.randn(1024,1024,device='cuda'); (x@x).sum().item()
f,t=torch.cuda.mem_get_info(); print('%.1f'%(f/2**30))
" 2>/dev/null | tail -1)
  case "$res" in
    ''|*[!0-9.]*) echo "  gpu$g: unusable (CUDA init failed)"; continue ;;
  esac
  if awk "BEGIN{exit !($res >= $MIN_FREE_GIB)}"; then
    echo "  gpu$g: usable (${res} GiB free)"
    USABLE="$USABLE $g"
  else
    echo "  gpu$g: skipped (only ${res} GiB free — in use)"
  fi
done
USABLE=$(echo $USABLE | tr -s ' ')
[ -n "$USABLE" ] || { echo "FATAL: no usable GPU"; exit 1; }
echo "worker GPUs:$USABLE"

for G in $USABLE; do
  nohup env MUJOCO_GL=egl WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$G \
  bash -c '
    G="$1"
    while IFS="|" read -r NAME ARGS; do
      [ -z "$NAME" ] && continue
      # atomic claim: only the winner proceeds
      mkdir "'"$CLAIM"'/$NAME" 2>/dev/null || continue
      OUT="'"$L"'/td_$NAME.jsonl"
      t=0
      while [ $t -lt '"$MAXTRY"' ]; do
        t=$((t+1))
        cd "'"$REPO"'" && "'"$PY"'" "'"$EB"'" $ARGS --output "$OUT" \
          > "'"$L"'/td_$NAME.log" 2>&1
        grep -q return_mean "$OUT" 2>/dev/null && break
        sleep 3
      done
      if grep -q return_mean "$OUT" 2>/dev/null; then
        echo "$NAME rc=0 try=$t gpu=$G" >> "'"$EXP"'/status30.log"
      else
        # release the claim so another worker may retry this job
        rmdir "'"$CLAIM"'/$NAME" 2>/dev/null
        echo "$NAME FAILED_${t}x gpu=$G" >> "'"$EXP"'/status30.log"
      fi
    done < "'"$JOBS"'"
    echo "POOL_WORKER_${G}_DONE" >> "'"$EXP"'/status30.log"
  ' _ "$G" > /dev/null 2>&1 &
  echo "  launched worker on GPU $G"
done

echo "LAUNCHED $(echo $USABLE | wc -w) pool workers"
echo "progress: grep -c 'rc=0' $EXP/status30.log ; total jobs: $(wc -l < "$JOBS")"
