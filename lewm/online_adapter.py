"""Online predictor adaptation for LeWM JEPA during evaluation (test-time training).

Design (pre-registered, 2026-07):
  * Trainable set: model.predictor ONLY. Encoder, projector, action_encoder and
    pred_proj stay frozen. The only BatchNorms in the model live in projector /
    pred_proj (verified on lewm_rc100 ckpts) and both stay in eval() mode at all
    times, so running stats are never polluted. The predictor contains Dropout
    only; it is toggled to train() for update forwards (matching the training
    regime) and restored to eval() immediately after.
  * Loss: the exact training objective in projector space,
        MSE(model.predict(emb[:, :H], act_emb[:, :H]), emb[:, P:H+P])
    with H=history_size=3, P=num_preds=1, plus a parameter anchor
    lambda * ||theta - theta0||^2. Context/target embeddings are produced by the
    frozen encoder+projector, so updates are pure supervised regression on a
    fixed representation (no drift).
  * Buffers: an online FIFO ring of clips captured during evaluation and an
    anchor buffer of clips sampled from the TRAIN side of the original training
    split (split reproduced exactly as in train.py, cf. quality_probe.py).
    Both store precomputed (emb, act_emb) — the frozen modules make raw pixels
    unnecessary, so updates cost only predictor fwd/bwd.
  * Capture geometry replicates the training clip geometry 1:1 (sliding start,
    pixels strided by frameskip, action row j = raw actions [t0+fs*j, t0+fs*(j+1))
    z-scored with the FULL-dataset train normalizer, NaN->0; dataset convention
    action[i] = action executed at state i). Actions are clamped to the action
    space bounds before normalization (the env clips internally, the planner
    may not).
  * Dead envs are excluded from capture with a STICKY per-round mask
    (world.terminateds/truncateds are transient: EnvPool returns fresh
    all-False arrays each step, so masked envs read as alive again one step
    after termination). Without the sticky mask, frozen terminal frames paired
    with the policy's NaN->0 (= normalized-mean) actions would teach the
    predictor identity dynamics, success-correlated.
  * Determinism / degenerate-equivalence gate: with updates_per_block=0 the
    adapter only encodes frames under no_grad (no RNG consumed, no parameter or
    BN-state mutation), so the eval trajectory must be identical to the frozen
    pipeline. Batch sampling uses a dedicated numpy Generator, never torch RNG.
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from stable_worldmodel.policy import WorldModelPolicy

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------
# training-pipeline replication helpers (verbatim logic from quality_probe.py)
# --------------------------------------------------------------------------

def val_split_lengths(n_clips_total: int, train_split: float):
    fracs = [train_split, 1.0 - train_split]
    lens = [int(math.floor(n_clips_total * f)) for f in fracs]
    remainder = n_clips_total - sum(lens)
    for i in range(remainder):
        lens[i % len(lens)] += 1
    return lens


def train_clip_ids(n_clips_total: int, train_split: float, train_seed: int):
    """The TRAIN side of train.py's seeded random clip split."""
    lens = val_split_lengths(n_clips_total, train_split)
    g = torch.Generator().manual_seed(train_seed)
    perm = torch.randperm(n_clips_total, generator=g).tolist()
    return perm[: lens[0]]


def action_normalizer(ds):
    """mean/std over the full raw action column, NaN rows dropped (as train.py)."""
    col = torch.from_numpy(np.asarray(ds.get_col_data("action")))
    col = col[~torch.isnan(col).any(dim=1)]
    mean = col.mean(0, keepdim=True).float()
    std = col.std(0, keepdim=True).float()
    std = torch.where(std > 0, std, torch.ones_like(std))
    return mean, std


def preprocess_pixels(pixels: torch.Tensor, img_size: int) -> torch.Tensor:
    """(B, T, C, H, W) uint8/float -> float32 ImageNet space, shorter-edge resize."""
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
            x.reshape(b * t, c, h, w), size=(new_h, new_w),
            mode="bilinear", antialias=True,
        ).reshape(b, t, c, new_h, new_w)
    return x


def preprocess_actions(action, mean, std, frameskip):
    """(B, T, frameskip*A) raw -> z-scored (train stats), NaN->0."""
    mean_t = mean.repeat(1, frameskip).view(1, 1, -1).to(action.device)
    std_t = std.repeat(1, frameskip).view(1, 1, -1).to(action.device)
    act = (action.float() - mean_t) / std_t
    return torch.nan_to_num(act, 0.0)


# --------------------------------------------------------------------------
# adapter
# --------------------------------------------------------------------------

class OnlineAdapter:
    def __init__(self, model, evaluator, cfg, dataset_name, cache_dir, seed,
                 device="cuda", log_file=None, img_size=224):
        self.model = model
        self.evaluator = evaluator
        self.cfg = cfg
        self.device = torch.device(device)
        self.img_size = int(img_size)
        self.rng = np.random.default_rng(int(seed) + 777)  # never torch RNG

        self.H = int(cfg.history_size)
        self.P = int(cfg.num_preds)
        self.fs = int(cfg.frameskip)
        self.num_steps = self.H + self.P
        self.span = self.num_steps * self.fs  # env steps per clip window
        self.updates_per_block = int(cfg.updates_per_block)

        self.world = None          # set by eval_online.py (alive mask source)
        self.act_low = None        # set via set_action_bounds
        self.act_high = None

        self.log_fh = open(log_file, "w") if log_file else None
        self.n_updates = 0
        self.round_idx = -1
        self.t_in_round = 0
        self._last_epi = None   # held reference: id() reuse would drop records
        self._dead = None       # sticky per-round dead mask

        # trainable set: predictor only; snapshot theta0 for the anchor
        # penalty. Frozen/gate arms (updates_per_block=0) leave the model's
        # requires_grad state untouched so the frozen invariant is auditable.
        self.params = []
        self.theta0 = []
        self.opt = None
        if self.updates_per_block > 0:
            self.params = [p for p in model.predictor.parameters()]
            for p in self.params:
                p.requires_grad_(True)
            self.theta0 = [p.detach().clone() for p in self.params]
            self.opt = torch.optim.AdamW(
                self.params, lr=float(cfg.lr),
                weight_decay=float(cfg.weight_decay),
            )

        # buffers filled lazily
        self._pix_hist = None   # per-env list of raw frame embeddings (deque-like list)
        self._act_hist = None   # per-env list of normalized raw action rows (A,)
        self.online_emb = None  # (cap, num_steps, D) on device
        self.online_act_emb = None
        self.online_n = 0
        self.online_ptr = 0

        # anchor stats + buffer (only if we will actually update)
        self.a_mean = None
        self.a_std = None
        self.anchor_emb = None
        self.anchor_act_emb = None
        self._ds_name = dataset_name
        self._cache_dir = cache_dir

    # ---------------- setup ----------------

    def set_action_bounds(self, low, high):
        self.act_low = np.asarray(low, dtype=np.float32)
        self.act_high = np.asarray(high, dtype=np.float32)

    def build_dataset_stats(self):
        """Action normalizer (always needed for capture) + anchor buffer (updates only)."""
        import stable_worldmodel as swm

        ds = swm.data.HDF5Dataset(
            self._ds_name,
            frameskip=self.fs,
            num_steps=self.num_steps,
            keys_to_load=["pixels", "action"],
            cache_dir=self._cache_dir,
        )
        self.a_mean, self.a_std = action_normalizer(ds)

        if self.updates_per_block <= 0:
            self._log({"type": "init", "anchor": 0,
                       "updates_per_block": self.updates_per_block})
            return
        assert int(self.cfg.anchor_size) > 0 and int(self.cfg.batch_anchor) > 0, (
            "online arms require an anchor buffer (anchor_size/batch_anchor > 0)"
        )

        ids = train_clip_ids(len(ds), float(self.cfg.train_split),
                             int(self.cfg.train_seed))
        n_anchor = min(int(self.cfg.anchor_size), len(ids))
        sel = self.rng.choice(len(ids), size=n_anchor, replace=False)
        pairs = sorted(ds.clip_indices[ids[i]] for i in sel)

        embs, acts = [], []
        bs = 64
        with torch.no_grad():
            for b0 in range(0, len(pairs), bs):
                batch = pairs[b0 : b0 + bs]
                eps = np.array([ep for ep, _ in batch])
                starts = np.array([s for _, s in batch])
                chunk = ds.load_chunk(eps, starts, starts + self.span)
                pixels = torch.stack([c["pixels"] for c in chunk])
                action = torch.stack([c["action"] for c in chunk])
                pixels = preprocess_pixels(pixels, self.img_size).to(self.device)
                action = preprocess_actions(
                    action, self.a_mean, self.a_std, self.fs
                ).to(self.device)
                info = self.model.encode({"pixels": pixels, "action": action})
                embs.append(info["emb"].detach())
                acts.append(info["act_emb"].detach())
        self.anchor_emb = torch.cat(embs)          # (Na, num_steps, D)
        self.anchor_act_emb = torch.cat(acts)      # (Na, num_steps, Ae)

        D = self.anchor_emb.shape[-1]
        Ae = self.anchor_act_emb.shape[-1]
        cap = int(self.cfg.buffer_size)
        self.online_emb = torch.zeros(cap, self.num_steps, D, device=self.device)
        self.online_act_emb = torch.zeros(cap, self.num_steps, Ae, device=self.device)
        self._log({"type": "init", "anchor": int(self.anchor_emb.shape[0]),
                   "emb_dim": D, "updates_per_block": self.updates_per_block})

    # ---------------- per-round lifecycle ----------------

    def start_round(self, round_idx, n_envs):
        self.round_idx = int(round_idx)
        self.t_in_round = 0
        self._dead = np.zeros(n_envs, dtype=bool)
        self._pix_hist = [[] for _ in range(n_envs)]
        self._act_hist = [[] for _ in range(n_envs)]

    def end_round(self, successes):
        self._log({
            "type": "round", "round": self.round_idx,
            "success": [bool(s) for s in np.asarray(successes).ravel()],
            "n_online": int(self.online_n), "n_updates": int(self.n_updates),
            "param_dist": self._param_dist(),
        })

    def close(self):
        self._log({"type": "final", "n_updates": int(self.n_updates),
                   "n_online": int(self.online_n),
                   "param_dist": self._param_dist()})
        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None

    # ---------------- capture ----------------

    def observe(self, raw_pixels, action):
        """Called once per env step with the raw obs batch and the action the
        policy just emitted (raw env units). Captures clips for alive envs,
        then possibly runs updates at action-block boundaries."""
        n = len(self._pix_hist)

        # STICKY dead mask: World's terminateds/truncateds are transient
        # (fresh all-False arrays each EnvPool.step for masked envs), so a
        # terminated env would read alive again from t+2. Accumulate instead.
        cur = np.zeros(n, dtype=bool)
        if self.world is not None:
            if self.world.terminateds is not None:
                cur |= np.asarray(self.world.terminateds, dtype=bool)
            if self.world.truncateds is not None:
                cur |= np.asarray(self.world.truncateds, dtype=bool)
        if self._dead is None:
            self._dead = np.zeros(n, dtype=bool)
        self._dead |= cur
        alive = np.where(~self._dead)[0]

        if alive.size > 0:
            pix = raw_pixels
            if isinstance(pix, torch.Tensor):
                pix = pix.numpy()
            pix = np.asarray(pix)
            if pix.ndim == 5:          # (n, t, H, W, C) -> last frame
                pix = pix[:, -1]
            pix_t = torch.from_numpy(
                np.ascontiguousarray(pix[alive])
            ).permute(0, 3, 1, 2).unsqueeze(1)          # (n_alive, 1, C, H, W)
            with torch.no_grad():
                pix_t = preprocess_pixels(pix_t, self.img_size).to(self.device)
                emb = self.model.encode({"pixels": pix_t})["emb"][:, 0]  # (n_alive, D)

            act = np.asarray(action, dtype=np.float32).reshape(n, -1)
            if self.act_low is not None:
                act = np.clip(act, self.act_low.reshape(1, -1),
                              self.act_high.reshape(1, -1))

            for row, i in enumerate(alive):
                self._pix_hist[i].append(emb[row])
                self._act_hist[i].append(act[i])
                if len(self._pix_hist[i]) > self.span:
                    self._pix_hist[i].pop(0)
                    self._act_hist[i].pop(0)
                # a full window (span frames) yields one training-geometry clip
                if len(self._pix_hist[i]) == self.span and self.online_emb is not None:
                    self._push_clip(i)

        self.t_in_round += 1
        # action-block boundary: run updates
        if (self.updates_per_block > 0 and self.online_emb is not None
                and self.t_in_round % self.fs == 0
                and self.online_n >= int(self.cfg.warmup_clips)):
            for _ in range(self.updates_per_block):
                self._update()

    def _push_clip(self, i):
        """Assemble one clip from env i's rolling window (training geometry)."""
        H, P, fs = self.H, self.P, self.fs
        # frames at window offsets 0, fs, 2fs, ..., (num_steps-1)*fs
        emb4 = torch.stack(
            [self._pix_hist[i][j * fs] for j in range(self.num_steps)]
        )  # (num_steps, D)
        # action row j = raw actions [j*fs, (j+1)*fs) z-scored; last row unused
        rows = []
        for j in range(self.num_steps):
            seg = self._act_hist[i][j * fs : (j + 1) * fs]
            if len(seg) == fs:
                rows.append(np.concatenate(seg, axis=0))
            else:  # final row extends past the window end: unused by the loss
                rows.append(np.zeros(fs * self._act_hist[i][0].shape[0],
                                     dtype=np.float32))
        act_raw = torch.from_numpy(np.stack(rows)).unsqueeze(0)  # (1, num_steps, fs*A)
        act_norm = preprocess_actions(
            act_raw, self.a_mean, self.a_std, fs
        ).to(self.device)
        with torch.no_grad():
            act_emb = self.model.action_encoder(act_norm)[0]  # (num_steps, Ae)

        p = self.online_ptr
        self.online_emb[p] = emb4
        self.online_act_emb[p] = act_emb
        self.online_ptr = (p + 1) % self.online_emb.shape[0]
        self.online_n = min(self.online_n + 1, self.online_emb.shape[0])

    # ---------------- updates ----------------

    def _task_loss(self, emb, act_emb, sham_first_n=0):
        pred = self.model.predict(emb[:, : self.H], act_emb[:, : self.H])
        tgt = emb[:, self.P : self.H + self.P]
        if sham_first_n > 1:
            # sham control: shuffle the ONLINE half's targets across clips —
            # updates of the same magnitude with no usable information
            perm = torch.as_tensor(
                self.rng.permutation(sham_first_n), device=tgt.device
            )
            tgt = torch.cat([tgt[:sham_first_n][perm], tgt[sham_first_n:]])
        return F.mse_loss(pred, tgt, reduction="none").mean(dim=(1, 2))  # (B,)

    def _update(self):
        cfg = self.cfg
        bo = min(int(cfg.batch_online), self.online_n)
        ba = int(cfg.batch_anchor)
        idx_o = torch.as_tensor(
            self.rng.integers(0, self.online_n, size=bo), device=self.device
        )
        idx_a = torch.as_tensor(
            self.rng.integers(0, self.anchor_emb.shape[0], size=ba),
            device=self.device,
        )
        emb = torch.cat([self.online_emb[idx_o], self.anchor_emb[idx_a]])
        act_emb = torch.cat([self.online_act_emb[idx_o],
                             self.anchor_act_emb[idx_a]])

        # dropout on in the predictor only (as in training); BN lives in the
        # frozen projector/pred_proj and stays eval()
        self.model.predictor.train()
        try:
            sham_n = bo if bool(self.cfg.get("sham", False)) else 0
            per = self._task_loss(emb, act_emb, sham_first_n=sham_n)
            pre_online = per[:bo].mean()
            pre_anchor = per[bo:].mean()
            loss = per.mean()
            anchor_pen = sum(
                (p - p0).pow(2).sum() for p, p0 in zip(self.params, self.theta0)
            )
            total = loss + float(cfg.anchor_lambda) * anchor_pen
            self.opt.zero_grad(set_to_none=True)
            total.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                self.params, float(cfg.grad_clip)
            )
            self.opt.step()
        finally:
            self.model.predictor.eval()

        self.n_updates += 1
        self._log({
            "type": "update", "round": self.round_idx, "t": self.t_in_round,
            "n_updates": self.n_updates, "n_online": int(self.online_n),
            "pre_loss_online": float(pre_online), "pre_loss_anchor": float(pre_anchor),
            "grad_norm": float(gnorm), "param_dist": self._param_dist(),
        })

    # ---------------- replan / epistemic logging ----------------

    def log_replan_if_any(self):
        epi = getattr(self.evaluator, "last_epistemic", None)
        if epi is None or epi is self._last_epi:
            return
        self._last_epi = epi
        prag = self.evaluator.last_pragmatic
        self._log({
            "type": "replan", "round": self.round_idx, "t": self.t_in_round,
            "epi_mean": float(epi.mean()), "epi_min": float(epi.min()),
            "epi_max": float(epi.max()), "prag_mean": float(prag.mean()),
        })

    # ---------------- misc ----------------

    def _param_dist(self):
        if not self.params:
            return 0.0
        with torch.no_grad():
            return float(
                sum((p - p0).pow(2).sum()
                    for p, p0 in zip(self.params, self.theta0)).sqrt()
            )

    def _log(self, obj):
        if self.log_fh:
            self.log_fh.write(json.dumps(obj) + "\n")
            self.log_fh.flush()


class OnlineWorldModelPolicy(WorldModelPolicy):
    """WorldModelPolicy that feeds each (obs, emitted action) pair to an
    OnlineAdapter after planning. With updates_per_block=0 the adapter is
    capture-only and the action stream is identical to the frozen policy."""

    def __init__(self, *args, adapter=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = adapter

    def get_action(self, info_dict, **kwargs):
        raw_pixels = info_dict.get("pixels")
        action = super().get_action(info_dict, **kwargs)
        if self.adapter is not None:
            self.adapter.log_replan_if_any()
            self.adapter.observe(raw_pixels, action)
        return action
