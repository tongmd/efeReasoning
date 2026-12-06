#!/usr/bin/env python3
"""Region-restricted one-step probe: exactly quality_probe's held-out one-step
MSE, but evaluated ONLY on val clips whose frames enter the held-out region R.
Establishes the mechanism link the global probe cannot see (R = 3.2% of frames):
hole-trained models should be much worse ON R-clips than volume/full models.

Usage: region_probe.py --ckpt X --dataset tworoom.h5 --xmin 150 --ymin 140
"""
from __future__ import annotations
import sys as _sys
_sys.path.insert(0, "/root/le-wm")
_sys.path.insert(0, "/root/exp")

import argparse, json, os
import numpy as np
import torch
import h5py

from quality_probe import (val_clip_indices, action_normalizer,
                           preprocess_pixels, preprocess_actions, probe_batch,
                           open_dataset, log)
import stable_worldmodel as swm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--xmin", type=float, default=150.0)
    p.add_argument("--ymin", type=float, default=140.0)
    p.add_argument("--n-clips", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    hist, num_preds, fs = 3, 1, 5
    span = (hist + num_preds) * fs

    ds = open_dataset(a.dataset, fs, hist + num_preds, None)
    val_ids = val_clip_indices(len(ds), 0.9, 3072)
    # region membership per clip: any frame of the raw span window in R
    with h5py.File(ds.h5_path, "r") as f:
        pa = f["pos_agent"][:]
        off = f["ep_offset"][:]
    inR = (pa[:, 0] > a.xmin) & (pa[:, 1] > a.ymin)
    pairs = []
    for i in val_ids:
        ep, st = ds.clip_indices[i]
        g0 = off[ep] + st
        if inR[g0 : g0 + span].any():
            pairs.append((ep, st))
    log(f"val clips total={len(val_ids)}, in-region={len(pairs)}")
    rng = np.random.default_rng(a.seed)
    sel = rng.choice(len(pairs), size=min(a.n_clips, len(pairs)), replace=False)
    pairs = sorted(pairs[i] for i in sel)

    a_mean, a_std = action_normalizer(ds)
    model = swm.wm.utils.load_pretrained(a.ckpt).to("cuda").eval()
    model.requires_grad_(False)

    one_sum = one_n = 0.0
    for b0 in range(0, len(pairs), a.batch_size):
        batch = pairs[b0 : b0 + a.batch_size]
        eps = np.array([e for e, _ in batch]); sts = np.array([s for _, s in batch])
        chunk = ds.load_chunk(eps, sts, sts + span)
        pixels = torch.stack([c["pixels"] for c in chunk])
        action = torch.stack([c["action"] for c in chunk])
        pixels = preprocess_pixels(pixels, 224).to("cuda")
        action = preprocess_actions(action, a_mean, a_std, fs).to("cuda")
        s1, n1, _, _ = probe_batch(model, pixels, action, hist, num_preds, num_preds)
        one_sum += s1; one_n += n1
    print(json.dumps({"ckpt": a.ckpt, "region_onestep_mse": one_sum / one_n,
                      "n_clips": len(pairs)}))


if __name__ == "__main__":
    main()
