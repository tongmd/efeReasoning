#!/usr/bin/env python3
"""Build the partial-coverage TwoRoom dataset + size-matched random-drop control.

Held-out region R = {x > 150, y > 140} (far corner of the right room; door is
unavoidable on-path with single-door topology, so the hole is a goal-corner
region instead — greedy paths to goals inside R necessarily enter it near the
end).

tworoom_partial.h5 : drops every episode whose agent path enters R
                     (the model never sees dynamics inside R).
tworoom_rand80.h5  : drops the same NUMBER of episodes uniformly at random
                     (seed 0) — separates "coverage hole" from "less data".

All row columns are copied verbatim per retained episode; ep_idx renumbered,
ep_len/ep_offset rebuilt. Attrs mirrored. Pixels LZF-compressed.
"""
import sys

import h5py
import numpy as np

try:  # the source pixels column uses a filter-plugin codec (blosc/zstd)
    import hdf5plugin  # noqa: F401  (import registers the HDF5 filter plugins)
except ImportError:
    pass

SRC = "/root/.stable_worldmodel/datasets/tworoom.h5"
DST_DIR = "/root/.stable_worldmodel/datasets"
XMIN, YMIN = 150.0, 140.0

src = h5py.File(SRC, "r")
pa = src["pos_agent"][:]
el = src["ep_len"][:]
off = src["ep_offset"][:]
n_rows = pa.shape[0]

inR = (pa[:, 0] > XMIN) & (pa[:, 1] > YMIN)
eprow = np.searchsorted(off, np.where(inR)[0], side="right") - 1
contam = np.zeros(len(el), bool)
contam[np.unique(eprow)] = True
keep_part = np.where(~contam)[0]
rng = np.random.default_rng(0)
keep_rand = np.sort(rng.choice(len(el), size=len(keep_part), replace=False))

print(f"region R: x>{XMIN}, y>{YMIN}; frame-occ {inR.mean()*100:.2f}%")
print(f"episodes: total {len(el)}, contaminated {contam.sum()} "
      f"({contam.mean()*100:.1f}%), kept {len(keep_part)}")
print(f"frames kept: partial {el[keep_part].sum()} "
      f"({el[keep_part].sum()/n_rows*100:.1f}%), "
      f"rand {el[keep_rand].sum()} ({el[keep_rand].sum()/n_rows*100:.1f}%)",
      flush=True)

row_cols = [k for k in src if src[k].shape[0] == n_rows]

for name, keep in [("tworoom_partial.h5", keep_part),
                   ("tworoom_rand80.h5", keep_rand)]:
    out = f"{DST_DIR}/{name}"
    dst = h5py.File(out, "w")
    for ak, av in src.attrs.items():
        dst.attrs[ak] = av
    n_out = int(el[keep].sum())
    for k in row_cols:
        s = src[k]
        dst.create_dataset(
            k, shape=(n_out,) + s.shape[1:], dtype=s.dtype, chunks=s.chunks,
            # NO compression: source is uncompressed; LZF here caused ~25x
            # read amplification (100-frame chunks per 4-frame clip) and
            # starved the training dataloader (1.1 it/s vs 4.2 uncompressed)
        )
        for ak, av in s.attrs.items():
            dst[k].attrs[ak] = av
    new_len = el[keep]
    new_off = np.concatenate([[0], np.cumsum(new_len)[:-1]])
    d = dst.create_dataset("ep_len", data=new_len.astype(src["ep_len"].dtype))
    for ak, av in src["ep_len"].attrs.items():
        d.attrs[ak] = av
    d = dst.create_dataset("ep_offset", data=new_off.astype(src["ep_offset"].dtype))
    for ak, av in src["ep_offset"].attrs.items():
        d.attrs[ak] = av

    pos = 0
    for j, e in enumerate(keep):
        a, b = int(off[e]), int(off[e] + el[e])
        m = b - a
        for k in row_cols:
            if k == "ep_idx":
                dst[k][pos:pos + m] = j
            else:
                dst[k][pos:pos + m] = src[k][a:b]
        pos += m
        if j % 500 == 0:
            print(f"{name}: {j}/{len(keep)}", flush=True)
    dst.close()
    print(f"{name}: DONE rows={pos}", flush=True)

print("ALL_DONE", flush=True)
