#!/usr/bin/env bash
# Minimal planning-eval venv for TD-MPC2 (inference only: load checkpoint,
# plan, step DMControl). NO training stack, NO wandb, NO video deps.
#
# Version rationale:
#  - torch==2.5.1        : KEEP — matches the upstream
#                          Dockerfile base image (pytorch/pytorch:2.5.1-cuda12.4).
#                          Code needs torch>=2.5 (torch.nn.Buffer in
#                          common/scale.py:2 and tdmpc2.py:41).
#  - tensordict==0.6.2   : release series matching torch 2.5.x. Needed for
#                          from_modules/TensorDictParams (common/layers.py:4,
#                          common/world_model.py:8). (Upstream docker uses
#                          tensordict-nightly with a torch nightly; for 2.5.1
#                          the 0.6.x release line is the compatible one.)
#  - dm-control==1.0.16, mujoco==3.1.2 : pins from docker/environment.yaml.
#  - gymnasium==0.29.1   : pin from docker/environment.yaml.
#  - hydra-core==1.3.2, omegaconf==2.3.0 : common/parser.py imports hydra;
#                          eval_battery.py builds cfg via OmegaConf directly.
#  - numpy==1.26.4       : env.yaml pins 1.24.4 (py3.9); 1.26.4 is the
#                          py3.10/3.11-compatible 1.x (avoid numpy 2.x with
#                          dm-control 1.0.16).
# torchrl is NOT needed for the eval path (only tensordict is imported).
set -euo pipefail

# Optional mirrors: export PIP_INDEX_URL / UV_PYTHON_INSTALL_MIRROR / HF_ENDPOINT
# before running if your network needs them; defaults use the official indexes.

VENV="${1:-$HOME/tdmpc2_venv}"
TDMPC2_ROOT="${TDMPC2_ROOT:-$HOME/tdmpc2/tdmpc2}"

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv not found (curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2
  exit 1
fi

# python 3.10 preferred (3.11 also fine for these pins)
uv venv "$VENV" --python 3.10 || uv venv "$VENV" --python 3.11

uv pip install --python "$VENV/bin/python" \
  "torch==2.5.1" \
  "tensordict==0.6.2" \
  "numpy==1.26.4" \
  "dm-control==1.0.16" \
  "mujoco==3.1.2" \
  "glfw==2.7.0" \
  "gymnasium==0.29.1" \
  "hydra-core==1.3.2" \
  "omegaconf==2.3.0" \
  "termcolor==2.4.0" \
  "tqdm==4.66.4" \
  "huggingface_hub"

# Headless rendering (state obs don't render, but env creation still inits GL).
cat > "$VENV/env.sh" <<EOF
export MUJOCO_GL=egl
export WANDB_MODE=disabled
export TDMPC2_ROOT=$TDMPC2_ROOT
EOF
echo "source $VENV/env.sh before running eval_battery.py"

# Smoke test (no GPU code): imports + config parse.
TDMPC2_ROOT="$TDMPC2_ROOT" "$VENV/bin/python" - <<'EOF'
import os, sys
os.environ['MUJOCO_GL'] = 'egl'
sys.path.insert(0, os.environ.get('TDMPC2_ROOT', os.path.expanduser('~/tdmpc2/tdmpc2')))
import torch, tensordict, dm_control, gymnasium, hydra, omegaconf
print('torch', torch.__version__, '| tensordict', tensordict.__version__)
from common import MODEL_SIZE
from common.parser import cfg_to_dataclass
print('tdmpc2 package imports OK, model_size=5 ->', MODEL_SIZE[5])
EOF
echo "venv ready: $VENV"
