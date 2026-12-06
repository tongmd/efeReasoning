#!/usr/bin/env bash
# Download 20 DMControl single-task TD-MPC2 checkpoints (5M params, seed 1)
# from HuggingFace: nicklashansen/tdmpc2.
#
# Repo layout VERIFIED on 2026-07-11 via
#   https://huggingface.co/api/models/nicklashansen/tdmpc2
# (327 files; 117 under dmcontrol/, 39 tasks x seeds {1,2,3}, files named
#  dmcontrol/<task>-<seed>.pt). All 20 files below exist in the repo.
#
# LOADING NOTE: these are the 5M single-task models -> load with
#   model_size=5  (enc_dim=256, mlp_dim=512, latent_dim=512, num_q=5)
# via evaluate.py / eval_battery.py. Each .pt is a {"model": state_dict}.
set -euo pipefail

# Optional: export HF_ENDPOINT to use an HF mirror.
REPO="nicklashansen/tdmpc2"
DEST="${1:-$HOME/tdmpc2_ckpts}"
SEED="${CKPT_SEED:-1}"

mkdir -p "$DEST"

# 20 tasks spanning easy / medium / hard (see NOTES.md for the grouping).
TASKS=(
  walker-walk
  walker-run
  walker-stand
  cheetah-run
  quadruped-walk
  quadruped-run
  acrobot-swingup
  finger-turn-hard
  finger-spin
  fish-swim
  hopper-hop
  hopper-stand
  humanoid-walk
  humanoid-run
  pendulum-swingup
  reacher-easy
  reacher-hard
  cup-catch
  cartpole-swingup-sparse
  dog-walk
)

# Prefer the new `hf` CLI, fall back to `huggingface-cli`.
if command -v hf >/dev/null 2>&1; then
  DL() { hf download "$REPO" "$1" --local-dir "$DEST"; }
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL() { huggingface-cli download "$REPO" "$1" --local-dir "$DEST"; }
else
  echo "ERROR: need 'hf' or 'huggingface-cli' (pip install -U huggingface_hub)" >&2
  exit 1
fi

FAIL=0
for t in "${TASKS[@]}"; do
  f="dmcontrol/${t}-${SEED}.pt"
  if [ -s "$DEST/$f" ]; then
    echo "[skip] $f (exists)"
    continue
  fi
  echo "[get ] $f"
  if ! DL "$f"; then
    echo "[FAIL] $f" >&2
    FAIL=1
  fi
done

echo
echo "Downloaded to: $DEST/dmcontrol/"
ls -lh "$DEST/dmcontrol/" 2>/dev/null | tail -n +2 | wc -l | xargs echo "files present:"
exit $FAIL
