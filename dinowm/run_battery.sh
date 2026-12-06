#!/bin/bash
# Adaptive-depth CEM battery runner for DINO-WM (wraps plan.py).
#
# Usage:
#   ./run_battery.sh ENV fixed N     [SEED] [N_EVALS] [GPU] [extra hydra k=v ...]
#   ./run_battery.sh ENV halt  EPS   [SEED] [N_EVALS] [GPU] [extra hydra k=v ...]
#   ./run_battery.sh ENV efe   BETA K [SEED] [N_EVALS] [GPU] [extra hydra k=v ...]
#
#   ENV  in {pusht|wall|point_maze}
#   fixed N    : fixed-depth baseline, N optimization iterations, no halting,
#                no all-success break (overthinking curves).
#   halt EPS   : adaCost halting with stall threshold EPS (K=1 deterministic
#                cost); opt_steps=MAX_STEPS acts as the depth budget.
#   efe BETA K : adaCost halting on the EFE score with K MC-dropout rollouts
#                and epistemic weight BETA (eps taken from $EPS, default 1e-2).
#   Defaults: SEED=99, N_EVALS=50, GPU=0. Any arg containing '=' is passed
#   through as a raw hydra override.
#
# Machine-layout knobs (env vars; all paths parameterized):
#   VENV=$HOME/venvs/dwm       # venv built from requirements/dwm_freeze.txt
#   REPO=$HOME/dino_wm         # upstream dino_wm checkout
#   CKPT_BASE=$HOME/wm_ckpt    # expects $CKPT_BASE/outputs/<model_name>/...
#   DATASET_DIR=$HOME/data
#   MAX_STEPS=30  GOAL_H=""(env default 5)  MODEL_EPOCH=latest  MODEL_NAME=$ENV
set -euo pipefail

VENV=${VENV:-$HOME/venvs/dwm}
REPO=${REPO:-$HOME/dino_wm}
CKPT_BASE=${CKPT_BASE:-$HOME/wm_ckpt}
DATASET_DIR=${DATASET_DIR:-$HOME/data}
MAX_STEPS=${MAX_STEPS:-30}
GOAL_H=${GOAL_H:-}
MODEL_EPOCH=${MODEL_EPOCH:-latest}
EPS=${EPS:-1e-2}

usage() { grep '^#' "$0" | head -25; exit 1; }

ENVNAME=${1:?missing ENV (pusht|wall|point_maze)}; shift
MODE=${1:?missing MODE (fixed|halt|efe)}; shift

case "$MODE" in
  fixed)
    N=${1:?fixed mode needs N (opt iterations)}; shift
    MODE_OVR=(planner.halt=false "planner.opt_steps=$N")
    TAG="fixed${N}"
    ;;
  halt)
    HEPS=${1:?halt mode needs EPS}; shift
    MODE_OVR=(planner.halt=true "planner.eps=$HEPS" "planner.opt_steps=$MAX_STEPS")
    TAG="halt_eps${HEPS}"
    ;;
  efe)
    BETA=${1:?efe mode needs BETA}; K=${2:?efe mode needs K}; shift 2
    MODE_OVR=(planner.halt=true "planner.eps=$EPS" "planner.beta=$BETA" \
              "planner.K=$K" "planner.opt_steps=$MAX_STEPS")
    TAG="efe_b${BETA}_K${K}_eps${EPS}"
    ;;
  *) echo "unknown MODE '$MODE'"; usage ;;
esac

# remaining args: bare tokens -> SEED / N_EVALS / GPU; anything with '=' -> hydra
POS=(); EXTRA=()
for a in "$@"; do
  case "$a" in *=*) EXTRA+=("$a") ;; *) POS+=("$a") ;; esac
done
SEED=${POS[0]:-99}
N_EVALS=${POS[1]:-50}
GPU=${POS[2]:-0}

# per-env protocol settings (goal_H/frameskip come from the env/model config;
# goal_source and objective alpha follow the repo's own plan_<env>.yaml)
case "$ENVNAME" in
  pusht)      GOAL_SOURCE=dset;         ALPHA=1 ;;
  wall)       GOAL_SOURCE=random_state; ALPHA=1 ;;
  point_maze) GOAL_SOURCE=random_state; ALPHA=0 ;;
  *) echo "unknown ENV '$ENVNAME'"; usage ;;
esac
MODEL_NAME=${MODEL_NAME:-$ENVNAME}

source "$VENV/bin/activate"
cd "$REPO"

export DATASET_DIR
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}
export PYTHONPATH=$TORCH_HOME/hub/facebookresearch_dinov2_main:${PYTHONPATH:-}
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR=1
# headless pygame / mujoco
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=$GPU

RUN_DIR="plan_outputs/${ENVNAME}_${TAG}_seed${SEED}_$(date +%Y%m%d%H%M%S)"

CMD=(python plan.py --config-name plan.yaml
  planner=cem_halt
  "model_name=$MODEL_NAME"
  "model_epoch=$MODEL_EPOCH"
  "ckpt_base_path=$CKPT_BASE"
  "seed=$SEED"
  "n_evals=$N_EVALS"
  n_plot_samples=0
  "goal_source=$GOAL_SOURCE"
  "objective.alpha=$ALPHA"
  "hydra.run.dir=$RUN_DIR"
  "${MODE_OVR[@]}"
)
[ -n "$GOAL_H" ] && CMD+=("goal_H=$GOAL_H")
[ ${#EXTRA[@]} -gt 0 ] && CMD+=("${EXTRA[@]}")

echo "[run_battery] ENV=$ENVNAME MODE=$MODE TAG=$TAG SEED=$SEED N_EVALS=$N_EVALS GPU=$GPU"
echo "[run_battery] logs -> $REPO/$RUN_DIR/logs.json"
printf '[run_battery] exec:'; printf ' %q' "${CMD[@]}"; printf '\n'

"${CMD[@]}"
