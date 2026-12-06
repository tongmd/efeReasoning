#!/bin/bash
# Shared-queue worker pool for the DINO-WM battery. Run ON qz2 (CFFF pod).
#
# Same atomic-claim design as kiti_wave30_pool.sh: every worker draws from one
# queue and claims each job with mkdir, so workers can be added or killed at any
# time without two of them racing on the same output file.
#
# qz2-specific: this is a Kubernetes pod whose / and /root are overlay and are
# lost on restart, while /cpfs01/projects-HDD/.../public is the persistent
# shared volume (verify with stat -c %d: 48 = persistent, 84 = overlay). Results
# are therefore written straight to the persistent volume, and only the venv,
# repo and extracted datasets live on the overlay -- all three are rebuildable
# from the zips and the freeze file.
#
# GPU selection is empirical: each candidate must allocate on the device and
# hold enough free VRAM before it earns a worker. Cheap insurance, and on the
# other box it caught GPUs that nvidia-smi reported as healthy.
#
# Idempotent: a job whose logs.json already holds an eval row is skipped, so
# this can be re-run after an eviction without redoing finished work.
set -uo pipefail

EXP=${EXP:-$HOME/dinowm_run}
PERSIST=${PERSIST:-/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aaai27-qz2-runs}
L=$PERSIST/logs_dwm
Q=$EXP/queue_dwm
CLAIM=$Q/claims
JOBS=$Q/jobs.txt
REPO=${REPO:-$EXP/dino_wm}
RB=${RB:-$EXP/dino_wm/run_battery.sh}
VENV=${VENV:-$HOME/venvs/dwm}
CKPT_BASE=${CKPT_BASE:-$EXP/ckpt_base}
DATASET_DIR=${DATASET_DIR:-$EXP/data}
MAXTRY=${MAXTRY:-3}
MIN_FREE_GIB=${MIN_FREE_GIB:-20}
# Must point at the relayed hub cache. Set unconditionally, not with :- — qz2
# exports a TORCH_HOME pointing at another project's cpfs01 cache, which holds
# the dinov2 repo but not the weights, so plan.py falls back to a download from
# dl.fbaipublicfiles.com that the box cannot reach and the job hangs instead of
# failing. Override with TORCH_HOME_FORCE if the cache ever moves.
TORCH_HOME=${TORCH_HOME_FORCE:-$HOME/.cache/torch}
[ -f "$TORCH_HOME/hub/checkpoints/dinov2_vits14_pretrain.pth" ] || {
  echo "FATAL: no DINOv2 weights under $TORCH_HOME"; exit 1; }

PY=$VENV/bin/python
[ -x "$PY" ] || { echo "FATAL: no python at $PY"; exit 1; }
[ -f "$JOBS" ] || { echo "FATAL: no queue at $JOBS (run dinowm_wave.sh first)"; exit 1; }
[ -x "$RB" ] || { echo "FATAL: no run_battery.sh at $RB"; exit 1; }

# Refuse to run if results would land on ephemeral storage.
mkdir -p "$L" "$CLAIM"
dev_p=$(stat -c %d "$L" 2>/dev/null)
dev_root=$(stat -c %d / 2>/dev/null)
if [ "$dev_p" = "$dev_root" ]; then
  echo "FATAL: $L is on the same device as / (dev=$dev_root) -- that is pod-ephemeral."
  echo "       Point PERSIST at the cpfs01 volume before launching."
  exit 1
fi
echo "results -> $L (dev=$dev_p, persistent; / is dev=$dev_root)"

# Pre-claim finished jobs so no worker repeats them.
pre=0
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  if [ -s "$L/$NAME/logs.json" ] && grep -q success "$L/$NAME/logs.json" 2>/dev/null; then
    mkdir "$CLAIM/$NAME" 2>/dev/null && pre=$((pre+1))
    grep -q "^$NAME rc=" "$PERSIST/status_dwm.log" 2>/dev/null || \
      echo "$NAME rc=0 try=1 gpu=reconciled" >> "$PERSIST/status_dwm.log"
  fi
done < "$JOBS"
echo "pre-claimed $pre already-complete jobs"

CANDIDATES=${GPUS:-0 1 2 3}
USABLE=""
for g in $CANDIDATES; do
  res=$(CUDA_VISIBLE_DEVICES=$g timeout 180 "$PY" -c "
import torch
x=torch.randn(2048,2048,device='cuda'); (x@x).sum().item()
f,t=torch.cuda.mem_get_info(); print('%.1f'%(f/2**30))
" 2>/dev/null | tail -1)
  case "$res" in
    ''|*[!0-9.]*) echo "  gpu$g: unusable (CUDA init failed)"; continue ;;
  esac
  if awk "BEGIN{exit !($res >= $MIN_FREE_GIB)}"; then
    echo "  gpu$g: usable (${res} GiB free)"
    USABLE="$USABLE $g"
  else
    echo "  gpu$g: skipped (only ${res} GiB free -- in use)"
  fi
done
USABLE=$(echo $USABLE | tr -s ' ')
[ -n "$USABLE" ] || { echo "FATAL: no usable GPU"; exit 1; }
echo "worker GPUs:$USABLE"

for G in $USABLE; do
  nohup env VENV="$VENV" REPO="$REPO" CKPT_BASE="$CKPT_BASE" \
    DATASET_DIR="$DATASET_DIR" MAX_STEPS=30 \
    TORCH_HOME="$TORCH_HOME" WANDB_MODE=offline \
  bash -c '
    G="$1"
    while IFS="|" read -r NAME ARGS; do
      [ -z "$NAME" ] && continue
      mkdir "'"$CLAIM"'/$NAME" 2>/dev/null || continue
      OUT="'"$L"'/$NAME"
      mkdir -p "$OUT"
      # The env name is the first ARGS token; wall uses the wall_single model
      # dir and dataset, so map it here or plan.py looks for outputs/wall/.
      ENVNAME=${ARGS%% *}
      case "$ENVNAME" in wall) MN=wall_single ;; *) MN=$ENVNAME ;; esac
      t=0
      while [ $t -lt '"$MAXTRY"' ]; do
        t=$((t+1))
        # run_battery.sh writes under $REPO/plan_outputs; copy the run dir to
        # the persistent volume afterwards so an eviction cannot lose it.
        # run_battery derives its run dir from ENV/MODE/N/seed, which is not
        # unique across arms: wall_fixed30 and wall_ensK5 are both
        # "wall fixed 30 <seed>", differing only in planner.K/beta, so they
        # share one plan_outputs dir and clobber the logs.json in it. Export
        # RUN_DIR keyed on the queue NAME, which is unique per job; the script
        # honours it for both its hydra override and the path it reports, so
        # there is no stdout to parse and no chance the two disagree.
        RD=plan_outputs/$NAME
        RUN_DIR=$RD MODEL_NAME=$MN "'"$RB"'" $ARGS "$G" \
          > "$OUT/run.log" 2>&1
        if [ -f "'"$REPO"'/$RD/logs.json" ]; then
          cp -f "'"$REPO"'/$RD/logs.json" "$OUT/logs.json" 2>/dev/null
          cp -f "'"$REPO"'/$RD/.hydra/config.yaml" "$OUT/config.yaml" 2>/dev/null
        fi
        grep -q success "$OUT/logs.json" 2>/dev/null && break
        sleep 5
      done
      if grep -q success "$OUT/logs.json" 2>/dev/null; then
        echo "$NAME rc=0 try=$t gpu=$G" >> "'"$PERSIST"'/status_dwm.log"
      else
        rmdir "'"$CLAIM"'/$NAME" 2>/dev/null
        echo "$NAME FAILED_${t}x gpu=$G" >> "'"$PERSIST"'/status_dwm.log"
      fi
    done < "'"$JOBS"'"
    echo "POOL_WORKER_${G}_DONE" >> "'"$PERSIST"'/status_dwm.log"
  ' _ "$G" > /dev/null 2>&1 &
  echo "  launched worker on GPU $G"
done

echo "LAUNCHED $(echo $USABLE | wc -w) pool workers"
echo "progress: grep -c 'rc=0' $PERSIST/status_dwm.log ; total jobs: $(wc -l < "$JOBS")"
