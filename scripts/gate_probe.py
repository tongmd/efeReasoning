#!/usr/bin/env python3
"""Gate probe v2: does MC-dropout disagreement mark the v4 hole region R?

Extends region_probe.py: rectangular region (min/max per dim), and for each
region reports BOTH held-out one-step MSE and K-rollout MC-dropout
disagreement (the exact epistemic statistic EFECostEvaluator uses: latent
variance over K dropout-perturbed predictions).

Regions probed (v4 geometry):
  in_hole  x(135,175] y(60,150]   -- the training hole of lewm_v4hole
  beyond   x(175,999] y(60,150]   -- on-path avoidable band
  far_null x(0,63]               -- left room, off-path control

Decision rule (per hole model vs ctrl/full models):
  disagreement(in_hole | hole-model) >> disagreement(in_hole | ctrl-model)
    -> signal marks the hole -> beta<0 eval matrix is worth running.
  otherwise -> the practical signal cannot see the hole -> skip the matrix,
    report the mechanism finding.

Usage:
  gate_probe.py --ckpts lewm_v4hole_s1,lewm_v4ctrl_s1,lewm_v4full_s1 [--k 4]
Runs on the FULL tworoom.h5 val split so hole models are probed on data they
never saw (the hole region is by construction unseen for them).
"""
from __future__ import annotations
import sys
sys.path.insert(0, "/root/le-wm")
sys.path.insert(0, "/root/exp")

import argparse
import json

import h5py
import numpy as np
import torch

import stable_worldmodel as swm
from quality_probe import (
    action_normalizer,
    open_dataset,
    preprocess_actions,
    preprocess_pixels,
    val_clip_indices,
    log,
)

REGIONS = {
    "in_hole":  dict(xmin=135.0, xmax=175.0, ymin=60.0, ymax=150.0),
    "beyond":   dict(xmin=175.0, xmax=1e9,   ymin=60.0, ymax=150.0),
    "far_null": dict(xmin=-1e9,  xmax=63.0,  ymin=-1e9, ymax=1e9),
}
HIST, NUM_PREDS, FS = 3, 1, 5
SPAN = (HIST + NUM_PREDS) * FS


def region_mask(pa, r):
    return ((pa[:, 0] > r["xmin"]) & (pa[:, 0] <= r["xmax"]) &
            (pa[:, 1] > r["ymin"]) & (pa[:, 1] <= r["ymax"]))


def dropout_train(model, flag):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train(flag)


@torch.no_grad()
def probe_pairs(model, ds, pairs, a_mean, a_std, batch_size, K):
    one_sum = one_n = 0.0
    disags = []
    for b0 in range(0, len(pairs), batch_size):
        batch = pairs[b0: b0 + batch_size]
        eps = np.array([e for e, _ in batch])
        sts = np.array([s for _, s in batch])
        chunk = ds.load_chunk(eps, sts, sts + SPAN)
        pixels = torch.stack([c["pixels"] for c in chunk])
        action = torch.stack([c["action"] for c in chunk])
        pixels = preprocess_pixels(pixels, 224).to("cuda")
        action = preprocess_actions(action, a_mean, a_std, FS).to("cuda")

        info = {"pixels": pixels, "action": action}
        info = model.encode(info)
        emb, act_emb = info["emb"], info["act_emb"]

        # deterministic one-step error (training criterion)
        pred = model.predict(emb[:, :HIST], act_emb[:, :HIST])
        tgt = emb[:, NUM_PREDS: HIST + NUM_PREDS]
        se = (pred - tgt).pow(2)
        one_sum += se.sum().item()
        one_n += se.numel()

        # K-rollout MC-dropout disagreement on the final-step prediction
        dropout_train(model, True)
        preds = []
        for _ in range(K):
            pk = model.predict(emb[:, :HIST], act_emb[:, :HIST])[:, -1]  # (B, D)
            preds.append(pk)
        dropout_train(model, False)
        P = torch.stack(preds)               # K x B x D
        disags.extend(P.var(dim=0).mean(dim=-1).tolist())  # per-clip mean latent var
    return one_sum / max(one_n, 1), float(np.mean(disags)), float(np.median(disags))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", required=True, help="comma-sep names; epoch 5 appended")
    p.add_argument("--n-clips", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="/root/exp/logs/gate_probe.json")
    a = p.parse_args()

    ds = open_dataset("tworoom.h5", FS, HIST + NUM_PREDS, None)
    val_ids = val_clip_indices(len(ds), 0.9, 3072)
    with h5py.File(ds.h5_path, "r") as f:
        pa = f["pos_agent"][:]
        off = f["ep_offset"][:]

    rng = np.random.default_rng(a.seed)
    region_pairs = {}
    for name, r in REGIONS.items():
        inR = region_mask(pa, r)
        pairs = []
        for i in val_ids:
            ep, st = ds.clip_indices[i]
            g0 = off[ep] + st
            if inR[g0: g0 + SPAN].any():
                pairs.append((ep, st))
        sel = rng.choice(len(pairs), size=min(a.n_clips, len(pairs)), replace=False)
        region_pairs[name] = sorted(pairs[i] for i in sel)
        log(f"{name}: {len(pairs)} val clips, probing {len(region_pairs[name])}")

    a_mean, a_std = action_normalizer(ds)
    out = {}
    for name in a.ckpts.split(","):
        ckpt = f"{name}/weights_epoch_5.pt"
        log(f"loading {ckpt}")
        model = swm.wm.utils.load_pretrained(ckpt).to("cuda").eval()
        model.requires_grad_(False)
        out[name] = {}
        for region, pairs in region_pairs.items():
            mse, dmean, dmed = probe_pairs(model, ds, pairs, a_mean, a_std,
                                           a.batch_size, a.k)
            out[name][region] = {"onestep_mse": mse, "disag_mean": dmean,
                                 "disag_med": dmed, "n": len(pairs)}
        r = out[name]
        log(f"{name}: err  in_hole={r['in_hole']['onestep_mse']:.4g} "
            f"beyond={r['beyond']['onestep_mse']:.4g} far={r['far_null']['onestep_mse']:.4g}")
        log(f"{name}: disag in_hole={r['in_hole']['disag_mean']:.4g} "
            f"beyond={r['beyond']['disag_mean']:.4g} far={r['far_null']['disag_mean']:.4g}")
        del model
        torch.cuda.empty_cache()

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    log("GATE_PROBE_DONE")


if __name__ == "__main__":
    main()
