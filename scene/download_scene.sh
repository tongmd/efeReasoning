#!/usr/bin/env bash
# Download OGBench-Scene (single) expert data for LeWM / stable-worldmodel.
#
# The HF repo galilai-group/ogb_scene_single is LANCE format (NOT tar.zst / h5):
#   ogb_scene_single.lance/data/0110...bb.lance  18,012,632,869 B (~16.8 GiB)
#   ogb_scene_single.lance/data/1011...5a.lance  19,635,888,258 B (~18.3 GiB)
#   + _versions/ manifest + _transactions/       (~12 KB)
#   total download ~37.7 GB
#
# Step 3 converts lance -> hdf5 because le-wm/eval.py hard-codes
# swm.data.HDF5Dataset. Expect the h5 at roughly 150-180 GB (cube: 20.5 GB
# lance <-> 95 GB h5, ~4.6x; scene is 1.84x cube in lance bytes).
# Ensure ~220 GB free on the target volume before running.
set -euo pipefail

# Optional: export HF_ENDPOINT to use an HF mirror.
STABLEWM_HOME="${STABLEWM_HOME:-$HOME/.stable_worldmodel}"
DATASETS_DIR="$STABLEWM_HOME/datasets/ogbench"
STAGING_DIR="$STABLEWM_HOME/downloads/ogb_scene_single"
LANCE_DIR="$DATASETS_DIR/ogb_scene_single.lance"
H5_OUT="$DATASETS_DIR/scene_single_expert.h5"

mkdir -p "$DATASETS_DIR" "$STAGING_DIR"

# 1) Download (resumable; retry loop for flaky mirror connections).
if [ ! -d "$LANCE_DIR" ]; then
  ok=0
  for i in 1 2 3 4 5; do
    if hf download galilai-group/ogb_scene_single \
        --repo-type dataset \
        --local-dir "$STAGING_DIR"; then
      ok=1; break
    fi
    echo "download attempt $i failed; retrying in 30s" >&2
    sleep 30
  done
  [ "$ok" -eq 1 ] || { echo "download failed after 5 attempts" >&2; exit 1; }

  # 2) "Extraction": lance is a directory table, nothing to unpack — just move
  #    it into datasets/ogbench/ to mirror the cube layout
  #    (datasets/ogbench/cube_single_expert.h5).
  mv "$STAGING_DIR/ogb_scene_single.lance" "$LANCE_DIR"
fi

# 3) Convert lance -> hdf5 so eval.py (HDF5Dataset) and the cube-style
#    train config (name: ogbench/scene_single_expert.h5) both work unchanged.
if [ ! -f "$H5_OUT" ]; then
  python - "$LANCE_DIR" "$H5_OUT" <<'PY'
import sys
from stable_worldmodel.data.utils import convert

src, dst = sys.argv[1], sys.argv[2]
convert(src, dst, dest_format='hdf5')
print(f'converted {src} -> {dst}')
PY
fi

echo "done:"
echo "  lance: $LANCE_DIR"
echo "  h5:    $H5_OUT"
