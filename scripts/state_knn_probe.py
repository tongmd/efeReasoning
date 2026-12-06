#!/usr/bin/env python3
"""State-space kNN control probe (CPU, minutes).

For the v4 tworoom hole geometry: distance from val-clip endpoints
(pos_agent, raw 2D state) to the HOLE TRAINING SET's positions.
By construction the hole training set has zero support in R, so in-hole
distances must blow up — the 'the information was in the input' control
against the latent-kNN blindness.

Usage: state_knn_probe.py --train-dataset tworoom_v4hole.h5 --out X.json
"""
from __future__ import annotations
import argparse
import json

import h5py
import numpy as np

REGIONS = {
    "in_hole":  dict(xmin=135.0, xmax=175.0, ymin=60.0, ymax=150.0),
    "beyond":   dict(xmin=175.0, xmax=1e9,   ymin=60.0, ymax=150.0),
    "far_null": dict(xmin=-1e9,  xmax=63.0,  ymin=-1e9, ymax=1e9),
}
DSETS = "/root/.stable_worldmodel/datasets"


def mask(pa, r):
    return ((pa[:, 0] > r["xmin"]) & (pa[:, 0] <= r["xmax"]) &
            (pa[:, 1] > r["ymin"]) & (pa[:, 1] <= r["ymax"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dataset", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--bank-size", type=int, default=200000)
    p.add_argument("--n-query", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ft = h5py.File(f"{DSETS}/{a.train_dataset}", "r")
    bank = ft["pos_agent"][:]
    rng = np.random.default_rng(0)
    if len(bank) > a.bank_size:
        bank = bank[rng.choice(len(bank), a.bank_size, replace=False)]

    fq = h5py.File(f"{DSETS}/tworoom.h5", "r")
    q_all = fq["pos_agent"][:]

    out = {}
    for name, r in REGIONS.items():
        idx = np.nonzero(mask(q_all, r))[0]
        idx = rng.choice(idx, min(a.n_query, len(idx)), replace=False)
        q = q_all[idx]
        # chunked kNN
        knn = []
        for i in range(0, len(q), 256):
            d = np.linalg.norm(q[i:i+256, None, :] - bank[None, :, :], axis=-1)
            knn.extend(np.sort(d, axis=1)[:, :a.k].mean(axis=1).tolist())
        out[name] = {"knn_mean": float(np.mean(knn)),
                     "knn_med": float(np.median(knn)), "n": len(q)}
        print(name, out[name], flush=True)

    with open(a.out, "w") as fh:
        json.dump({"train_dataset": a.train_dataset, "results": out}, fh, indent=1)
    print("STATE_KNN_DONE")


if __name__ == "__main__":
    main()
