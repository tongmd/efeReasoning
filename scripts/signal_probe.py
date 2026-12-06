#!/usr/bin/env python3
"""Uncertainty-signal comparison probe (v4 hole geometry).

Three modes, one script — all report per-region statistics over the same val
clips of the FULL tworoom dataset (regions: in_hole / beyond / far_null):

  --mode ensemble : cross-model prediction variance over a GROUP of
                    independently trained models (the 'better than dropout?'
                    test). Loads all models in --models at once.
  --mode knn      : latent kNN distance to the model's OWN training set
                    (support/coverage signal). --train-dataset must be the
                    dataset the model was trained on (v4hole models ->
                    tworoom_v4hole.h5). Distances computed on final-frame
                    encoder latents.
  --mode rollout  : per-model 5-step open-loop rollout with MC-dropout K=4;
                    reports final-step disagreement AND rollout latent MSE vs
                    encoded ground truth (does multi-step accumulation expose
                    the hole?).

Output: one JSON per invocation (--out).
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
ROLL_STEPS = 5
ROLL_SPAN = (HIST + ROLL_STEPS) * FS


def region_mask(pa, r):
    return ((pa[:, 0] > r["xmin"]) & (pa[:, 0] <= r["xmax"]) &
            (pa[:, 1] > r["ymin"]) & (pa[:, 1] <= r["ymax"]))


def collect_region_pairs(ds, span, n_clips, seed):
    val_ids = val_clip_indices(len(ds), 0.9, 3072)
    with h5py.File(ds.h5_path, "r") as f:
        pa = f["pos_agent"][:]
        off = f["ep_offset"][:]
    rng = np.random.default_rng(seed)
    out = {}
    for name, r in REGIONS.items():
        inR = region_mask(pa, r)
        pairs = []
        for i in val_ids:
            ep, st = ds.clip_indices[i]
            g0 = off[ep] + st
            if g0 + span <= len(pa) and inR[g0: g0 + span].any():
                pairs.append((ep, st))
        sel = rng.choice(len(pairs), size=min(n_clips, len(pairs)), replace=False)
        out[name] = sorted(pairs[i] for i in sel)
        log(f"{name}: {len(pairs)} candidates, probing {len(out[name])}")
    return out


def load_model(name):
    m = swm.wm.utils.load_pretrained(f"{name}/weights_epoch_5.pt").to("cuda").eval()
    m.requires_grad_(False)
    return m


def load_batch(ds, batch, span, a_mean, a_std):
    eps = np.array([e for e, _ in batch])
    sts = np.array([s for _, s in batch])
    chunk = ds.load_chunk(eps, sts, sts + span)
    pixels = torch.stack([c["pixels"] for c in chunk])
    action = torch.stack([c["action"] for c in chunk])
    pixels = preprocess_pixels(pixels, 224).to("cuda")
    action = preprocess_actions(action, a_mean, a_std, FS).to("cuda")
    return pixels, action


@torch.no_grad()
def mode_ensemble(args, ds, pairs, a_mean, a_std):
    models = [load_model(n) for n in args.models.split(",")]
    out = {}
    for region, ps in pairs.items():
        vars_ = []
        for b0 in range(0, len(ps), args.batch_size):
            pixels, action = load_batch(ds, ps[b0:b0 + args.batch_size], SPAN, a_mean, a_std)
            preds = []
            for m in models:
                info = m.encode({"pixels": pixels, "action": action})
                p = m.predict(info["emb"][:, :HIST], info["act_emb"][:, :HIST])[:, -1]
                preds.append(p)
            P = torch.stack(preds)                       # M x B x D
            vars_.extend(P.var(dim=0).mean(dim=-1).tolist())
        out[region] = {"xmodel_var_mean": float(np.mean(vars_)),
                       "xmodel_var_med": float(np.median(vars_)), "n": len(ps)}
        log(f"[ensemble] {region}: {out[region]['xmodel_var_mean']:.5g}")
    return out


@torch.no_grad()
def mode_knn(args, ds, pairs, a_mean, a_std):
    model = load_model(args.models)
    # --- build train-latent bank from the model's own training dataset -----
    tds = open_dataset(args.train_dataset, FS, HIST + NUM_PREDS, None)
    tr_ids = [i for i in range(len(tds))
              if i not in set(val_clip_indices(len(tds), 0.9, 3072))] \
        if args.train_dataset == "tworoom.h5" else list(range(len(tds)))
    rng = np.random.default_rng(1)
    bank_ids = rng.choice(tr_ids, size=min(args.bank_size, len(tr_ids)), replace=False)
    t_mean, t_std = action_normalizer(tds)
    bank = []
    bank_pairs = sorted(tds.clip_indices[i] for i in bank_ids)
    for b0 in range(0, len(bank_pairs), args.batch_size):
        pixels, action = load_batch(tds, bank_pairs[b0:b0 + args.batch_size], SPAN, t_mean, t_std)
        info = model.encode({"pixels": pixels, "action": action})
        bank.append(info["emb"][:, -1])                  # final-frame latent
    bank = torch.cat(bank)                               # N x D
    log(f"[knn] bank: {bank.shape[0]} train latents from {args.train_dataset}")

    out = {}
    for region, ps in pairs.items():
        dists = []
        for b0 in range(0, len(ps), args.batch_size):
            pixels, action = load_batch(ds, ps[b0:b0 + args.batch_size], SPAN, a_mean, a_std)
            info = model.encode({"pixels": pixels, "action": action})
            q = info["emb"][:, -1]                       # B x D
            d = torch.cdist(q, bank)                     # B x N
            knn = d.topk(args.k, largest=False).values.mean(dim=1)
            dists.extend(knn.tolist())
        out[region] = {"knn_mean": float(np.mean(dists)),
                       "knn_med": float(np.median(dists)), "n": len(ps)}
        log(f"[knn] {region}: {out[region]['knn_mean']:.5g}")
    return out


@torch.no_grad()
def mode_rollout(args, ds, pairs, a_mean, a_std):
    model = load_model(args.models)

    def dropout_train(flag):
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train(flag)

    out = {}
    for region, ps in pairs.items():
        disags, mses = [], []
        for b0 in range(0, len(ps), args.batch_size):
            pixels, action = load_batch(ds, ps[b0:b0 + args.batch_size], ROLL_SPAN, a_mean, a_std)
            info = model.encode({"pixels": pixels, "action": action})
            emb, act = info["emb"], action
            # K dropout rollouts, ROLL_STEPS open-loop
            dropout_train(True)
            finals = []
            for _ in range(args.kk):
                er = emb[:, :HIST].clone()
                aseq = act[:, :HIST]
                for t in range(ROLL_STEPS):
                    a_emb = model.action_encoder(aseq)
                    step = model.predict(er[:, -HIST:], a_emb[:, -HIST:])[:, -1:]
                    er = torch.cat([er, step], dim=1)
                    aseq = torch.cat([aseq, act[:, HIST + t: HIST + t + 1]], dim=1)
                finals.append(er[:, -1])
            dropout_train(False)
            F = torch.stack(finals)                      # K x B x D
            disags.extend(F.var(dim=0).mean(dim=-1).tolist())
            # deterministic rollout MSE vs encoded ground truth
            er = emb[:, :HIST].clone()
            aseq = act[:, :HIST]
            for t in range(ROLL_STEPS):
                a_emb = model.action_encoder(aseq)
                step = model.predict(er[:, -HIST:], a_emb[:, -HIST:])[:, -1:]
                er = torch.cat([er, step], dim=1)
                aseq = torch.cat([aseq, act[:, HIST + t: HIST + t + 1]], dim=1)
            mse = (er[:, -1] - emb[:, HIST + ROLL_STEPS - 1]).pow(2).mean(dim=-1)
            mses.extend(mse.tolist())
        out[region] = {"roll_disag_mean": float(np.mean(disags)),
                       "roll_mse_mean": float(np.mean(mses)), "n": len(ps)}
        log(f"[rollout] {region}: disag={out[region]['roll_disag_mean']:.5g} "
            f"mse={out[region]['roll_mse_mean']:.5g}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["ensemble", "knn", "rollout"])
    p.add_argument("--models", required=True,
                   help="ensemble: comma-sep group; knn/rollout: single name")
    p.add_argument("--train-dataset", default="tworoom.h5",
                   help="knn mode: the model's own training dataset")
    p.add_argument("--n-clips", type=int, default=96)
    p.add_argument("--bank-size", type=int, default=4096)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--kk", type=int, default=4, help="dropout rollouts (rollout mode)")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ds = open_dataset("tworoom.h5", FS,
                      HIST + (ROLL_STEPS if args.mode == "rollout" else NUM_PREDS), None)
    span = ROLL_SPAN if args.mode == "rollout" else SPAN
    pairs = collect_region_pairs(ds, span, args.n_clips, args.seed)
    a_mean, a_std = action_normalizer(ds)

    fn = {"ensemble": mode_ensemble, "knn": mode_knn, "rollout": mode_rollout}[args.mode]
    res = fn(args, ds, pairs, a_mean, a_std)
    with open(args.out, "w") as fh:
        json.dump({"mode": args.mode, "models": args.models,
                   "train_dataset": args.train_dataset, "results": res}, fh, indent=1)
    log("PROBE_DONE")


if __name__ == "__main__":
    main()
