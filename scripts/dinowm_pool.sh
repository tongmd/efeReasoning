#!/bin/bash
# Worker pool for the DINO-WM battery. Run ON kiti.
#
# Same shared-queue + atomic-mkdir claim design as kiti_wave30_pool.sh, with one
# addition: this wave has to coexist with the TD-MPC2 wave, which owns most GPUs.
# A DINO-WM run needs several GiB (DINOv2 encoder + K rollouts), so a worker only
# starts once a GPU both passes CUDA init and reports enough genuinely free VRAM,
# and it re-probes between jobs instead of dying on OOM.
#
# Idempotent: a job whose logs.json already exists is pre-claimed and skipped.
set -uo pipefail

EXP=${EXP:-$HOME/dinowm_run}
Q=$EXP/queue_dwm
CLAIM=$Q/claims
JOBS=$Q/jobs.txt
L=$EXP/logs_dwm
STATUS=$EXP/status_dwm.log
RUNNER=${RUNNER:-$EXP/run_battery.sh}

export VENV=${VENV:-$HOME/venvs/dwm}
export REPO=${REPO:-$EXP/dino_wm}
export CKPT_BASE=${CKPT_BASE:-$EXP/ckpt_base}
export DATASET_DIR=${DATASET_DIR:-$EXP/data}
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}

PY=$VENV/bin/python
MIN_FREE_GIB=${MIN_FREE_GIB:-9}
NWORKERS=${NWORKERS:-2}
WAIT_S=${WAIT_S:-300}

[ -x "$PY" ]     || { echo "FATAL: no python at $PY"; exit 1; }
[ -f "$JOBS" ]   || { echo "FATAL: no queue at $JOBS (run dinowm_wave.sh first)"; exit 1; }
[ -f "$RUNNER" ] || { echo "FATAL: no runner at $RUNNER"; exit 1; }
mkdir -p "$CLAIM" "$L"

# Wall runs need wall_single; pusht needs pusht. plan.py resolves MODEL_NAME.
model_for() { case "$1" in wall) echo wall_single ;; pusht) echo pusht ;; *) echo "$1" ;; esac; }

# Pre-claim finished work so no worker repeats it.
pre=0
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  if [ -s "$L/$NAME/logs.json" ]; then
    mkdir "$CLAIM/$NAME" 2>/dev/null && pre=$((pre+1))
    grep -q "^$NAME rc=" "$STATUS" 2>/dev/null || \
      echo "$NAME rc=0 gpu=reconciled" >> "$STATUS"
  fi
done < "$JOBS"
echo "pre-claimed $pre already-complete jobs"

# Probe one GPU: must pass CUDA init AND hold MIN_FREE_GIB. Prints free GiB.
probe_gpu() {
  CUDA_VISIBLE_DEVICES=$1 timeout 150 "$PY" -c "
import torch
x=torch.randn(2048,2048,device='cuda'); (x@x).sum().item()
f,t=torch.cuda.mem_get_info(); print('%.1f'%(f/2**30))
" 2>/dev/null | tail -1
}

pick_gpu() {
  for g in ${GPUS:-0 1 2 3 4 5 6 7}; do
    r=$(probe_gpu "$g")
    case "$r" in ''|*[!0-9.]*) continue ;; esac
    awk "BEGIN{exit !($r >= $MIN_FREE_GIB)}" && { echo "$g"; return 0; }
  done
  return 1
}

# The workers below run in `bash -c` children, which do not inherit shell
# functions or plain variables unless they are exported.
export -f probe_gpu pick_gpu model_for
export PY MIN_FREE_GIB GPUS="${GPUS:-0 1 2 3 4 5 6 7}"

# The worker body is a separate file rather than an inline `bash -c` string:
# nesting quotes deeply enough to interpolate every path is what broke this
# script once already. Paths arrive through the exported variables above.
export CLAIM L STATUS JOBS RUNNER WAIT_S

WORKER=$EXP/.dwm_worker.sh
cat > "$WORKER" <<'WORKER_EOF'
#!/bin/bash
# One DINO-WM pool worker. Draws jobs from $JOBS, claims each with an atomic
# mkdir, waits for a GPU with genuinely free VRAM, then runs the battery.
set -uo pipefail
W=${1:?worker id}
while IFS='|' read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  mkdir "$CLAIM/$NAME" 2>/dev/null || continue
  # The TD-MPC2 wave may own every GPU; wait rather than die on OOM.
  G=""
  while [ -z "$G" ]; do
    G=$(pick_gpu) || { sleep "$WAIT_S"; G=""; }
  done
  ENVNAME=${ARGS%% *}
  OUT="$L/$NAME"
  mkdir -p "$OUT"
  # RUN_DIR must be absolute: run_battery.sh cd's into the repo first.
  MODEL_NAME=$(model_for "$ENVNAME") RUN_DIR="$OUT" \
    bash "$RUNNER" $ARGS "$G" > "$OUT/run.log" 2>&1
  if [ -s "$OUT/logs.json" ]; then
    echo "$NAME rc=0 gpu=$G" >> "$STATUS"
  else
    rmdir "$CLAIM/$NAME" 2>/dev/null   # release so another worker may retry
    echo "$NAME FAILED gpu=$G" >> "$STATUS"
  fi
done < "$JOBS"
echo "DWM_WORKER_${W}_DONE" >> "$STATUS"
WORKER_EOF
chmod +x "$WORKER"

for w in $(seq 1 "$NWORKERS"); do
  nohup bash "$WORKER" "$w" > /dev/null 2>&1 &
  echo "  launched DINO-WM worker $w"
done

echo "LAUNCHED $NWORKERS workers; total jobs: $(wc -l < "$JOBS")"
echo "progress: grep -c rc=0 $STATUS"
