#!/usr/bin/env python3
"""Encoder-OOD probe: is the hole's real cost in the ENCODER?

Puzzle it resolves: hole models' one-step dynamics error inside R is NOT
elevated, yet success on in-hole goals collapses (44-48 vs 78). Hypothesis:
goal images showing the agent inside R are encoder-OOD for hole models —
z_goal is corrupted, so the pragmatic term aims at garbage from step one.

Test: sample frames (goal images) whose pos_agent is in-region vs out-region.
Encode each image with all hole models and all full models. Report, per
region: mean ||z_hole(x) − z̄_full(x)|| (divergence of hole encoders from the
full-model consensus), normalized by the within-full-group spread. If in-hole
divergence >> out-hole divergence, the encoder is the diseased organ — and
the beta penalty (which acts on dynamics disagreement) treats the wrong one.
"""
from __future__ import annotations
import sys
sys.path.insert(0, "/root/le-wm")
sys.path.insert(0, "/root/exp_tools")

import argparse
import json

import h5py
import numpy as np
import torch

import stable_worldmodel as swm
from quality_probe import preprocess_pixels, log

REGIONS = {
    "in_hole":  dict(xmin=135.0, xmax=175.0, ymin=60.0, ymax=150.0),
    "beyond":   dict(xmin=175.0, xmax=1e9,   ymin=60.0, ymax=150.0),
    "far_null": dict(xmin=-1e9,  xmax=63.0,  ymin=-1e9, ymax=1e9),
}
DSETS = "/root/.stable_worldmodel/datasets"


def mask(pa, r):
    return ((pa[:, 0] > r["xmin"]) & (pa[:, 0] <= r["xmax"]) &
            (pa[:, 1] > r["ymin"]) & (pa[:, 1] <= r["ymax"]))


@torch.no_grad()
def encode_frames(model, frames):
    zs = []
    for i in range(0, len(frames), 32):
        px = torch.from_numpy(frames[i:i+32]).permute(0, 3, 1, 2)  # B,C,H,W uint8
        px = preprocess_pixels(px.unsqueeze(1), 224).to("cuda")    # B,1,C,H,W
        info = model.encode({"pixels": px})
        zs.append(info["emb"][:, 0].cpu())
    return torch.cat(zs)  # N x D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hole-models", default="lewm_v4hole_s1,lewm_v4hole_s2,lewm_v4hole_s3,lewm_v4hole_s4,lewm_v4hole_s5")
    p.add_argument("--full-models", default="lewm_v4full_s1,lewm_v4full_s2,lewm_v4full_s3,lewm_v4full_s4,lewm_v4full_s5")
    p.add_argument("--n-frames", type=int, default=192)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    f = h5py.File(f"{DSETS}/tworoom.h5", "r")
    pa = f["pos_agent"][:]
    rng = np.random.default_rng(0)
    region_frames = {}
    for name, r in REGIONS.items():
        idx = np.sort(rng.choice(np.nonzero(mask(pa, r))[0],
                                 a.n_frames, replace=False))
        region_frames[name] = f["pixels"][list(idx)]     # N,H,W,C uint8
        log(f"{name}: {len(idx)} frames")

    def load(n):
        m = swm.wm.utils.load_pretrained(f"{n}/weights_epoch_5.pt").to("cuda").eval()
        m.requires_grad_(False)
        return m

    Z = {}  # (group, model, region) -> N x D
    for grp, names in (("hole", a.hole_models), ("full", a.full_models)):
        for n in names.split(","):
            model = load(n)
            for region, frames in region_frames.items():
                Z[(grp, n, region)] = encode_frames(model, frames)
            del model
            torch.cuda.empty_cache()
            log(f"encoded {n}")

    out = {}
    hole_names = a.hole_models.split(",")
    full_names = a.full_models.split(",")
    for region in REGIONS:
        fz = torch.stack([Z[("full", n, region)] for n in full_names])  # F x N x D
        consensus = fz.mean(dim=0)                                       # N x D
        spread = (fz - consensus).norm(dim=-1).mean().item()             # within-full spread
        div = torch.stack([ (Z[("hole", n, region)] - consensus).norm(dim=-1)
                            for n in hole_names ])                       # H x N
        out[region] = {
            "hole_div_mean": float(div.mean()),
            "full_spread": spread,
            "normalized": float(div.mean() / max(spread, 1e-9)),
            "n_frames": int(consensus.shape[0]),
        }
        log(f"{region}: hole-div={out[region]['hole_div_mean']:.4g} "
            f"full-spread={spread:.4g} ratio={out[region]['normalized']:.3f}")

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    log("ENCODER_OOD_DONE")


if __name__ == "__main__":
    main()
