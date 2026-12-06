#!/usr/bin/env python3
"""PushT contact-configuration hole: truncation-based angle-sector removal.

The positive-example counterpart to the TwoRoom smooth-dynamics hole: contact
response varies non-smoothly with block angle, so a model that never saw the
sector should NOT be able to interpolate it away.

Sector: block angle (state[:,4] mod 2pi) in [4.19, 5.76) — 14.3% of frames,
contaminating ~35% of episodes; away from the dominant [0.52,1.05) mass so
truncation keeps most prefixes long.

Outputs (lzf, frame-aligned chunks inherited from source):
  pusht_v5hole.h5 : episodes truncated at first entry into the sector
  pusht_v5ctrl.h5 : volume-matched random-pairing control (coverage kept)
"""
import h5py
import numpy as np

try:
    import hdf5plugin  # registers filters if source uses them
except ImportError:
    pass
COMP = dict(compression="lzf")

SRC = "/root/.stable_worldmodel/datasets/pusht_expert_train.h5"
DST_DIR = "/root/.stable_worldmodel/datasets"
ALO, AHI = 4.19, 5.76
MIN_LEN = 8

src = h5py.File(SRC, "r")
ang = src["state"][:, 4] % (2 * np.pi)
el = src["ep_len"][:]
off = src["ep_offset"][:]
n_ep, n_rows = len(el), len(ang)

inS = (ang >= ALO) & (ang < AHI)
print(f"sector [{ALO},{AHI}): frame-occ {inS.mean()*100:.2f}%", flush=True)

keep_len = el.copy()
n_trunc = 0
for i in range(n_ep):
    seg = inS[off[i]: off[i] + el[i]]
    hits = np.nonzero(seg)[0]
    if len(hits):
        keep_len[i] = hits[0]
        n_trunc += 1
keep_hole = keep_len.copy()
drop = keep_hole < MIN_LEN
print(f"truncated: {n_trunc}/{n_ep} ({n_trunc/n_ep*100:.1f}%), stubs dropped: {drop.sum()}")
print(f"frames kept (hole): {keep_hole[~drop].sum()}/{n_rows} "
      f"({keep_hole[~drop].sum()/n_rows*100:.1f}%)", flush=True)

rng = np.random.default_rng(0)
perm = rng.permutation(n_ep)
keep_ctrl = np.minimum(el, keep_hole[perm])
ctrl_S = sum(int(inS[off[i]: off[i] + keep_ctrl[i]].sum()) for i in range(n_ep))
print(f"ctrl frames in sector: {ctrl_S/max(keep_ctrl.sum(),1)*100:.2f}% (coverage kept)")
print(f"frames kept (ctrl): {keep_ctrl[keep_ctrl>=MIN_LEN].sum()/n_rows*100:.1f}%", flush=True)

row_cols = [k for k in src if src[k].shape[0] == n_rows]

for name, keep in (("pusht_v5hole.h5", keep_hole), ("pusht_v5ctrl.h5", keep_ctrl)):
    sel = keep >= MIN_LEN
    eps = np.nonzero(sel)[0]
    new_len = keep[eps]
    new_off = np.concatenate([[0], np.cumsum(new_len)[:-1]])
    total = int(new_len.sum())
    dst = h5py.File(f"{DST_DIR}/{name}", "w")
    for ak, av in src.attrs.items():
        dst.attrs[ak] = av
    for k in row_cols:
        shape = (total,) + src[k].shape[1:]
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
        elif k in ("ep_idx", "episode_idx"):
            dst.create_dataset(k, data=np.arange(len(eps), dtype=src[k].dtype))
        elif k == "ep_offset":
            dst.create_dataset("ep_offset", data=new_off.astype(src["ep_offset"].dtype))
        else:
            dst.create_dataset(k, data=src[k][:])
    dst.close()
    print(f"{name}: {len(eps)} episodes, {total} frames", flush=True)
print("ALL_DONE")
