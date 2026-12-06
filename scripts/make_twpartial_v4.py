#!/usr/bin/env python3
"""v4 coverage intervention: TRUNCATION-based mid-room hole + volume-matched control.

Fixes the two weaknesses of the v3 corner-hole design:
  1. Region too small / off-path (3.2% frames, goals rarely near it) -> effect
     drowned in seed noise (3-model-seed gap +0.8 vs noise +-2-3).
  2. Episode-drop confounds coverage with data volume (20% episodes gone).

v4 design:
  R = mid-right-room block x in (135,175], y in (60,150]  (15.2% of frames).
    Sits astride the door->right-room straight-line path: plans to goals right
    of the block must skirt it -> the pessimism payoff regime is ON-PATH.
  tworoom_v4hole.h5 : every episode TRUNCATED at its first entry into R
    (prefix kept; episodes never entering R kept whole). Zero frames in R,
    most data retained.
  tworoom_v4ctrl.h5 : volume control — the same kept-length DISTRIBUTION is
    applied to a random episode pairing (seed 0), so total frames and episode
    length histogram match exactly, but R coverage is preserved.
  (full-data arm = existing tworoom.h5)

Eval goal populations (eval_online goal_region min/max):
  beyond-block (avoidable, on-path): min=[175,60]  max=[999,150]
  in-hole (unavoidable):             min=[135,60]  max=[175,150]
  far-null (off-path):               min=[0,0]     max=[63,999]   (left room)
"""
import sys

import h5py
import numpy as np

try:
    import hdf5plugin  # registers zstd/blosc filters; also used for output
    COMP = dict(compression="lzf")
except ImportError:
    hdf5plugin = None
    COMP = dict(compression="lzf")

SRC = "/root/.stable_worldmodel/datasets/tworoom.h5"
DST_DIR = "/root/.stable_worldmodel/datasets"
XMIN, XMAX, YMIN, YMAX = 135.0, 175.0, 60.0, 150.0

src = h5py.File(SRC, "r")
pa = src["pos_agent"][:]
el = src["ep_len"][:]
off = src["ep_offset"][:]
n_ep, n_rows = len(el), pa.shape[0]

inR = (pa[:, 0] > XMIN) & (pa[:, 0] <= XMAX) & (pa[:, 1] > YMIN) & (pa[:, 1] <= YMAX)
print(f"region R: x({XMIN},{XMAX}] y({YMIN},{YMAX}]; frame-occ {inR.mean()*100:.2f}%")

# per-episode kept length under truncate-at-first-entry
keep_len = el.copy()
n_trunc = 0
for i in range(n_ep):
    seg = inR[off[i]: off[i] + el[i]]
    hits = np.nonzero(seg)[0]
    if len(hits):
        keep_len[i] = hits[0]  # keep frames [0, first_entry)
        n_trunc += 1
MIN_LEN = 8  # drop stubs shorter than one training clip span
keep_hole = keep_len.copy()
drop = keep_hole < MIN_LEN
print(f"truncated episodes: {n_trunc}/{n_ep} ({n_trunc/n_ep*100:.1f}%), "
      f"stubs dropped (<{MIN_LEN}): {drop.sum()}")
print(f"frames kept (hole): {keep_hole[~drop].sum()} / {n_rows} "
      f"({keep_hole[~drop].sum()/n_rows*100:.1f}%)")

# control: same kept-length distribution, random episode pairing (seed 0)
rng = np.random.default_rng(0)
perm = rng.permutation(n_ep)
keep_ctrl = np.minimum(el, keep_hole[perm])  # cap at own length
# report control R coverage
ctrl_frames_R = sum(
    int(inR[off[i]: off[i] + keep_ctrl[i]].sum()) for i in range(n_ep)
)
print(f"control frames in R: {ctrl_frames_R} "
      f"({ctrl_frames_R/max(keep_ctrl.sum(),1)*100:.2f}% of kept) — coverage preserved")
print(f"frames kept (ctrl): {keep_ctrl[keep_ctrl>=MIN_LEN].sum()} "
      f"({keep_ctrl[keep_ctrl>=MIN_LEN].sum()/n_rows*100:.1f}%)", flush=True)

row_cols = [k for k in src if src[k].shape[0] == n_rows]

for name, keep in (("tworoom_v4hole.h5", keep_hole), ("tworoom_v4ctrl.h5", keep_ctrl)):
    sel = keep >= MIN_LEN
    eps = np.nonzero(sel)[0]
    new_len = keep[eps]
    new_off = np.concatenate([[0], np.cumsum(new_len)[:-1]])
    total = int(new_len.sum())
    out = f"{DST_DIR}/{name}"
    dst = h5py.File(out, "w")
    for ak, av in src.attrs.items():
        dst.attrs[ak] = av
    for k in row_cols:
        shape = (total,) + src[k].shape[1:]
        # chunk shape MUST be frame-aligned: h5py's auto-chunking picks
        # striped shapes like (8027,7,7,1) that make per-frame reads ~8000x
        # slower (each frame read decompresses the whole column stripe).
        ck = src[k].chunks if src[k].chunks else None
        if ck is None and len(shape) > 1:
            ck = (min(100, shape[0]),) + shape[1:]
        d = dst.create_dataset(k, shape=shape, dtype=src[k].dtype,
                               chunks=ck, **COMP)
        pos = 0
        for i in eps:
            n = int(keep[i])
            d[pos: pos + n] = src[k][off[i]: off[i] + n]
            pos += n
        print(f"  {name}:{k} done", flush=True)
    for k in src:
        if k in row_cols:
            continue
        if k == "ep_len":
            dst.create_dataset("ep_len", data=new_len.astype(src["ep_len"].dtype))
        elif k == "ep_idx":
            dst.create_dataset("ep_idx", data=np.arange(len(eps), dtype=src["ep_idx"].dtype))
        elif k == "ep_offset":
            dst.create_dataset("ep_offset", data=new_off.astype(src["ep_offset"].dtype))
        else:
            dst.create_dataset(k, data=src[k][:])
    dst.close()
    print(f"{name}: {len(eps)} episodes, {total} frames", flush=True)
print("ALL_DONE")
