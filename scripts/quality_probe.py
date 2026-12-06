#!/usr/bin/env python3
"""Held-out world-model prediction-error probe for LeWM JEPA checkpoints.

Produces the x-axis of a model-quality dose-response: one-step (teacher-forced)
latent prediction MSE and open-loop rollout latent MSE, averaged over random
held-out clips, printed as one JSON line on stdout:

    {"ckpt": ..., "dataset": ..., "onestep_mse": ..., "rollout_mse": ..., "n_clips": ...}

API facts (verified on the training server, 2026-07):

  * Checkpoints load via swm.wm.utils.load_pretrained(name_or_path): resolves
    a .pt file / folder (relative to <cache>/checkpoints/ or absolute) with a
    sibling config.json, hydra-instantiates jepa.JEPA and loads the state dict.

  * jepa.JEPA (/root/le-wm/jepa.py):
      - model.encode(info): info['pixels'] (B, T, C, H, W) float ->
        info['emb'] (B, T, D) = projector(encoder cls token); if 'action' in
        info -> info['act_emb'] = action_encoder(info['action']).
      - model.predict(emb, act_emb): (B, T, D), (B, T, A_emb) -> (B, T, D);
        output position i is the prediction num_preds steps after position i.
      - model.rollout(...) (inference): autoregressive loop that appends
        predict(emb[:, -HS:], act_emb[:, -HS:])[:, -1:] each step (HS =
        history_size). The open-loop rollout below replicates that loop 1:1.

  * Training objective (/root/le-wm/train.py, lejepa_forward):
      batch['action'] = nan_to_num(action, 0.0)
      out = model.encode(batch)
      pred = model.predict(emb[:, :history_size], act_emb[:, :history_size])
      loss = MSE(pred, emb[:, num_preds:])           # teacher-forced one-step
    Defaults (config/train/lewm.yaml + data/*.yaml): history_size=3,
    num_preds=1, frameskip=5, num_steps = history_size + num_preds = 4,
    img_size=224, seed=3072, train_split=0.9.

  * SPLIT CONVENTION (verified in /root/le-wm/train.py): training does NOT use
    an episode-prefix split. It uses a seeded random CLIP-level split:
        rnd_gen = torch.Generator().manual_seed(cfg.seed)          # 3072
        train_set, val_set = spt.data.random_split(
            dataset, lengths=[cfg.train_split, 1 - cfg.train_split],
            generator=rnd_gen)
    where spt.data.random_split is a verbatim copy of
    torch.utils.data.random_split (floor(frac*n) per split, remainder
    distributed round-robin, then a single torch.randperm(n, generator=g)).
    This probe reproduces exactly that permutation with --train-seed /
    --train-split and evaluates ONLY on the val indices, so it is held out
    w.r.t. the actual training split. (An episode-prefix "last 10%" would NOT
    be held out under this convention.)

  * Data pipeline (stable_worldmodel/data/formats/hdf5.py + dataset.py):
      - HDF5Dataset(name|path, frameskip, num_steps, keys_to_load, ...);
        clip_indices = [(ep, start) for each episode with length >= span,
        start in range(length - span + 1)], span = num_steps * frameskip.
        len(dataset) = number of clips; the training split permutes exactly
        this index set, so the probe builds the dataset with the TRAINING
        num_steps/frameskip to reproduce it.
      - _load_slice strides every column EXCEPT 'action' by frameskip;
        load_chunk/__getitem__ reshape action to (num_steps, frameskip*A_dim)
        (matches action_encoder.input_dim = frameskip * action_dim).
      - Transforms (train.py + /root/le-wm/utils.py): pixels -> uint8 HWC
        permuted to CHW by the reader, then ToImage (float32, scale to [0,1],
        ImageNet mean/std) + Resize(img_size, bilinear antialias, shorter
        edge); every non-pixels key z-scored with mean/std(0) (torch .std,
        unbiased) computed over the FULL column with NaN rows dropped
        (ZScoreNormalizer). NaNs in action survive normalization and are
        zeroed in the forward (nan_to_num).

Metrics:
  - onestep_mse: exact training criterion on held-out clips at the training
    span: MSE(predict(emb[:, :H], act_emb[:, :H]), emb[:, num_preds:H+num_preds]).
  - rollout_mse: open-loop rollout, replicating JEPA.rollout's loop: start
    from H real embeddings, feed predictions back, truncate context to the
    last H steps, use ground-truth (normalized) actions; MSE against the
    encoded real embeddings over --rollout-steps future steps. Default
    --rollout-steps = num_preds, i.e. the training span (with num_preds=1 the
    rollout horizon equals one step; pass a larger value for longer horizons —
    clips are then filtered to val clips that still fit inside their episode).

CLI:
    python quality_probe.py --ckpt <name-or-path> --dataset <name.h5> \
        --n-clips 512 --device cuda --seed 0

Dependencies: numpy, h5py (via stable_worldmodel), torch, stable_worldmodel.
"""

from __future__ import annotations
import sys as _sys
_sys.path.insert(0, "/root/le-wm")  # make jepa.JEPA resolvable

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import stable_worldmodel as swm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# dataset / split
# --------------------------------------------------------------------------

def open_dataset(dataset_arg: str, frameskip: int, num_steps: int, cache_dir):
    """Open a swm HDF5 dataset by path or by cache name ('foo' / 'foo.h5')."""
    kwargs = dict(
        frameskip=frameskip,
        num_steps=num_steps,
        keys_to_load=["pixels", "action"],
        cache_dir=cache_dir,
    )
    if os.path.sep in dataset_arg or os.path.exists(dataset_arg):
        return swm.data.HDF5Dataset(path=dataset_arg, **kwargs)
    name = dataset_arg[:-3] if dataset_arg.endswith(".h5") else dataset_arg
    return swm.data.HDF5Dataset(name=name, **kwargs)


def val_clip_indices(n_clips_total: int, train_split: float, train_seed: int):
    """Reproduce train.py's val split exactly.

    train.py: spt.data.random_split(dataset, [train_split, 1 - train_split],
    generator=torch.Generator().manual_seed(seed)) -- a verbatim copy of
    torch.utils.data.random_split: floor(frac*n) per split, remainder handed
    out round-robin, indices from a single randperm.
    """
    fracs = [train_split, 1.0 - train_split]  # same float math as train.py
    lens = [int(math.floor(n_clips_total * f)) for f in fracs]
    remainder = n_clips_total - sum(lens)
    for i in range(remainder):
        lens[i % len(lens)] += 1
    g = torch.Generator().manual_seed(train_seed)
    perm = torch.randperm(n_clips_total, generator=g).tolist()
    return perm[lens[0]:]  # the val subset indices, in permutation order


def action_normalizer(ds) -> tuple[torch.Tensor, torch.Tensor]:
    """mean/std over the full raw action column, NaN rows dropped.

    Matches le-wm utils.get_column_normalizer: torch .mean(0)/.std(0)
    (unbiased std). Computed on the FULL dataset, exactly as in train.py.
    """
    col = torch.from_numpy(np.asarray(ds.get_col_data("action")))
    col = col[~torch.isnan(col).any(dim=1)]
    mean = col.mean(0, keepdim=True).float()
    std = col.std(0, keepdim=True).float()
    std = torch.where(std > 0, std, torch.ones_like(std))
    return mean, std


# --------------------------------------------------------------------------
# preprocessing (replicates train.py transforms)
# --------------------------------------------------------------------------

def preprocess_pixels(pixels: torch.Tensor, img_size: int) -> torch.Tensor:
    """(B, T, C, H, W) uint8/float -> float32 in ImageNet space, resized.

    Mirrors ToImage(float32, scale=True, ImageNet mean/std) + Resize(img_size)
    (shorter-edge, bilinear, antialias) from le-wm utils.get_img_preprocessor.
    """
    x = pixels.float()
    if pixels.dtype == torch.uint8:
        x = x / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 1, 3, 1, 1)
    x = (x - mean) / std

    b, t, c, h, w = x.shape
    if min(h, w) != img_size:
        if h <= w:
            new_h, new_w = img_size, int(img_size * w / h)
        else:
            new_h, new_w = int(img_size * h / w), img_size
        x = F.interpolate(
            x.reshape(b * t, c, h, w),
            size=(new_h, new_w),
            mode="bilinear",
            antialias=True,
        ).reshape(b, t, c, new_h, new_w)
    return x


def preprocess_actions(
    action: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    frameskip: int,
) -> torch.Tensor:
    """(B, T, frameskip*A) raw -> z-scored, NaN->0 (training order).

    The training pipeline z-scores the raw (span, A) actions before the
    (num_steps, frameskip*A) reshape; tiling the per-dim stats frameskip
    times is numerically identical post-reshape.
    """
    mean_t = mean.repeat(1, frameskip).view(1, 1, -1).to(action.device)
    std_t = std.repeat(1, frameskip).view(1, 1, -1).to(action.device)
    act = (action.float() - mean_t) / std_t
    return torch.nan_to_num(act, 0.0)


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------

@torch.no_grad()
def probe_batch(model, pixels, action, hist, num_preds, rollout_steps):
    """Return (onestep_se_sum, onestep_n, rollout_se_sum, rollout_n)."""
    info = {"pixels": pixels, "action": action}
    info = model.encode(info)
    emb = info["emb"]          # (B, T, D)
    act_emb = info["act_emb"]  # (B, T, A_emb)

    # --- one-step (teacher-forced), exactly the training criterion ---------
    pred = model.predict(emb[:, :hist], act_emb[:, :hist])            # (B, H, D)
    tgt = emb[:, num_preds : hist + num_preds]                        # (B, H, D)
    one_se = (pred - tgt).pow(2)

    # --- open-loop rollout (replicates JEPA.rollout's inner loop) ----------
    emb_roll = emb[:, :hist].clone()
    act_seq = action[:, :hist]
    preds = []
    for t in range(rollout_steps):
        a_emb = model.action_encoder(act_seq)
        step = model.predict(emb_roll[:, -hist:], a_emb[:, -hist:])[:, -1:]
        preds.append(step)
        emb_roll = torch.cat([emb_roll, step], dim=1)
        act_seq = torch.cat([act_seq, action[:, hist + t : hist + t + 1]], dim=1)
    pred_traj = torch.cat(preds, dim=1)                               # (B, R, D)
    tgt_traj = emb[:, hist : hist + rollout_steps]
    roll_se = (pred_traj - tgt_traj).pow(2)

    return (
        one_se.sum().item(), one_se.numel(),
        roll_se.sum().item(), roll_se.numel(),
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Held-out one-step / open-loop latent prediction-error "
        "probe for LeWM JEPA world models."
    )
    p.add_argument("--ckpt", required=True, help="checkpoint name or path for swm.wm.utils.load_pretrained")
    p.add_argument("--dataset", required=True, help="swm HDF5 dataset name (e.g. tworoom.h5) or path")
    p.add_argument("--n-clips", type=int, default=512, help="held-out clips to average over")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0, help="clip-sampling seed (probe-side)")
    p.add_argument("--batch-size", type=int, default=64)
    # training-run conventions (defaults = /root/le-wm/config/train/lewm.yaml)
    p.add_argument("--train-seed", type=int, default=3072, help="cfg.seed used by train.py's random_split")
    p.add_argument("--train-split", type=float, default=0.9, help="cfg.train_split used by train.py")
    p.add_argument("--history-size", type=int, default=3, help="cfg.history_size (context length)")
    p.add_argument("--num-preds", type=int, default=1, help="cfg.num_preds (prediction shift)")
    p.add_argument("--frameskip", type=int, default=5, help="dataset frameskip used in training")
    p.add_argument("--img-size", type=int, default=224, help="cfg.img_size")
    p.add_argument("--rollout-steps", type=int, default=None,
                   help="open-loop horizon in model steps (default: num-preds = training span)")
    p.add_argument("--cache-dir", default=None,
                   help="swm cache dir (default: $LOCAL_DATASET_DIR or swm default, as in train.py)")
    args = p.parse_args(argv)

    hist = args.history_size
    num_preds = args.num_preds
    rollout_steps = args.rollout_steps if args.rollout_steps is not None else num_preds
    train_num_steps = hist + num_preds           # num_steps used in training
    need_steps = hist + max(rollout_steps, num_preds)
    cache_dir = args.cache_dir or os.environ.get("LOCAL_DATASET_DIR", None)

    device = torch.device(args.device)

    # ---- dataset with the TRAINING clip geometry (reproduces clip_indices) --
    ds = open_dataset(args.dataset, args.frameskip, train_num_steps, cache_dir)
    n_total = len(ds)
    log(f"dataset: {ds.h5_path} | clips={n_total} episodes={len(ds.lengths)} "
        f"span={train_num_steps}x{args.frameskip}")

    # ---- held-out split: reproduce train.py's seeded random clip split -----
    val_ids = val_clip_indices(n_total, args.train_split, args.train_seed)
    val_pairs = [ds.clip_indices[i] for i in val_ids]
    if rollout_steps > num_preds:  # longer horizon must still fit the episode
        span_needed = need_steps * args.frameskip
        val_pairs = [
            (ep, s) for ep, s in val_pairs if s + span_needed <= ds.lengths[ep]
        ]
    log(f"held-out val clips: {len(val_pairs)} "
        f"(train_split={args.train_split}, train_seed={args.train_seed})")
    if not val_pairs:
        log("no usable held-out clips")
        return 1

    rng = np.random.default_rng(args.seed)
    n_use = min(args.n_clips, len(val_pairs))
    sel = rng.choice(len(val_pairs), size=n_use, replace=False)
    pairs = sorted(val_pairs[i] for i in sel)  # sort for HDF5 read locality

    # ---- normalization stats (full-dataset, as in train.py) ----------------
    a_mean, a_std = action_normalizer(ds)

    # ---- model --------------------------------------------------------------
    model = swm.wm.utils.load_pretrained(args.ckpt)
    model = model.to(device).eval()
    model.requires_grad_(False)

    # ---- evaluate -----------------------------------------------------------
    one_sum = one_n = roll_sum = roll_n = 0.0
    span = need_steps * args.frameskip
    for b0 in range(0, len(pairs), args.batch_size):
        batch = pairs[b0 : b0 + args.batch_size]
        eps = np.array([ep for ep, _ in batch])
        starts = np.array([s for _, s in batch])
        chunk = ds.load_chunk(eps, starts, starts + span)
        pixels = torch.stack([c["pixels"] for c in chunk])   # (B, T, C, H, W)
        action = torch.stack([c["action"] for c in chunk])   # (B, T, fs*A)

        pixels = preprocess_pixels(pixels, args.img_size).to(device)
        action = preprocess_actions(action, a_mean, a_std, args.frameskip).to(device)

        s1, n1, s2, n2 = probe_batch(
            model, pixels, action, hist, num_preds, rollout_steps
        )
        one_sum += s1; one_n += n1; roll_sum += s2; roll_n += n2
        log(f"  batch {b0 // args.batch_size + 1}/"
            f"{(len(pairs) + args.batch_size - 1) // args.batch_size} done")

    result = {
        "ckpt": args.ckpt,
        "dataset": args.dataset,
        "onestep_mse": one_sum / one_n,
        "rollout_mse": roll_sum / roll_n,
        "n_clips": n_use,
    }
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
