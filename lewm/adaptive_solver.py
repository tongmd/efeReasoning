"""Adaptive-depth CEM v2: EFE-signal-controlled halting of the refinement loop.

Halting signals (halt_signal):
  - "cost": EMA-smoothed elite planning cost; stall when its relative
    improvement < rel_eps for `patience` consecutive steps. (v1 + EMA denoise)
  - "efe": requires BOTH the pragmatic elite EMA to stall AND the epistemic
    elite EMA to settle (|relative change| < epi_eps) — "stop thinking when
    no more free energy descends AND no more uncertainty is being reshaped".
    Reads component signals stashed by EFECostEvaluator (last_pragmatic /
    last_epistemic).

EMA (ema_alpha) suppresses the MC-dropout cost noise that made v1 max-out.
Sanity: patience >= n_steps reproduces CEMSolver bit-for-bit.
"""

import json
import os
import time

import numpy as np
import torch

from stable_worldmodel.planning.solver import CEMSolver
from stable_worldmodel.planning.solver.utils import prepare_init_action


class AdaptiveCEMSolver(CEMSolver):
    """CEM with EFE-signal early stopping per batch (per env when batch_size=1).

    Args:
        cost: Costable evaluator (EFECostEvaluator for halt_signal="efe").
        rel_eps: Stall threshold on the relative improvement of the EMA cost.
        patience: Consecutive stalled steps required to halt.
        min_steps: Never halt before this many steps.
        ema_alpha: EMA weight for the new observation (1.0 = no smoothing).
        halt_signal: "cost" or "efe" (see module docstring).
        epi_eps: Settle threshold on |relative change| of epistemic EMA.
        **kw: Forwarded to CEMSolver (n_steps acts as the max depth).
    """

    def __init__(
        self,
        cost,
        rel_eps=1e-2,
        patience=2,
        min_steps=3,
        ema_alpha=0.5,
        halt_signal="cost",  # cost|efe|var|mean_change|elite|eli_sc|best
        elite_thresh=0.8,
        epi_eps=5e-2,
        **kw,
    ):
        super().__init__(cost, **kw)
        self.rel_eps = float(rel_eps)
        self.patience = int(patience)
        self.min_steps = int(min_steps)
        self.ema_alpha = float(ema_alpha)
        self.halt_signal = str(halt_signal)
        self.elite_thresh = float(elite_thresh)
        self.epi_eps = float(epi_eps)
        self._log_path = os.environ.get("ADAPTIVE_LOG", "")

    def solve(self, info_dict, init_action=None):
        start_time = time.time()
        outputs = {"costs": [], "mean": [], "var": [], "iters": []}

        total_envs = len(next(iter(info_dict.values())))

        init_action = prepare_init_action(
            self.cost,
            info_dict,
            init_action,
            self.horizon,
            n_envs=total_envs,
            action_dim=self.action_dim,
        )

        mean, var = self.init_action_distrib(total_envs, init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        for cb in self.callbacks:
            cb.reset()

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx

            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = (
                        self.dtype if v_batch.is_floating_point() else None
                    )
                    v_batch = (
                        v_batch.to(device=self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(current_bs, self.num_samples, *v_batch.shape[1:])
                    )
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(
                        v_batch[:, None, ...], self.num_samples, axis=1
                    )
                expanded_infos[k] = v_batch

            final_batch_cost = None
            steps_used = self.n_steps
            cost_ema = None
            prev_cost_ema = None
            epi_ema = None
            prev_epi_ema = None
            first_elite = None
            last_prag = None
            last_epi = None
            stall = 0
            prev_elites = None
            prev_var_mean = None
            traj = [] if os.environ.get("ADAPTIVE_LOG_STEPS") else None

            for cb in self.callbacks:
                cb.start_batch()

            for step in range(self.n_steps):
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                    dtype=self.dtype,
                )
                candidates = candidates * batch_var.unsqueeze(
                    1
                ) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean

                costs = self.cost.get_cost(expanded_infos, candidates)

                topk_vals, topk_inds = torch.topk(
                    costs, k=self.topk, dim=1, largest=False
                )
                batch_indices = (
                    torch.arange(current_bs, device=self.device)
                    .unsqueeze(1)
                    .expand(-1, self.topk)
                )
                topk_candidates = candidates[batch_indices, topk_inds]

                prev_mean_t = batch_mean
                prev_var_t = batch_var
                batch_mean = topk_candidates.mean(dim=1)
                batch_var = topk_candidates.std(dim=1)

                for cb in self.callbacks:
                    cb(
                        step=step,
                        candidates=candidates,
                        costs=costs,
                        topk_vals=topk_vals,
                        topk_inds=topk_inds,
                        topk_candidates=topk_candidates,
                        mean=batch_mean,
                        var=batch_var,
                        prev_mean=prev_mean_t,
                        prev_var=prev_var_t,
                    )

                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

                # ---- EFE-signal halting ----
                elite = float(topk_vals.mean().item())
                if first_elite is None:
                    first_elite = elite
                # elite epistemic/pragmatic components (if evaluator provides)
                lp = getattr(self.cost, "last_pragmatic", None)
                le = getattr(self.cost, "last_epistemic", None)
                if lp is not None:
                    last_prag = float(lp[batch_indices, topk_inds].mean().item())
                if le is not None:
                    last_epi = float(le[batch_indices, topk_inds].mean().item())
                if traj is not None:
                    traj.append(
                        [round(elite, 4), last_prag and round(last_prag, 4), last_epi and round(last_epi, 6)]
                    )

                a = self.ema_alpha
                sig = last_prag if (self.halt_signal == "efe" and last_prag is not None) else elite
                cost_ema = sig if cost_ema is None else a * sig + (1 - a) * cost_ema
                if last_epi is not None:
                    epi_ema = (
                        last_epi
                        if epi_ema is None
                        else a * last_epi + (1 - a) * epi_ema
                    )

                halt_now = False
                stalled = None
                if self.halt_signal == "var":
                    v = float(batch_var.mean().item())
                    if prev_var_mean is not None:
                        stalled = (prev_var_mean - v) / max(prev_var_mean, 1e-8) < self.rel_eps
                    prev_var_mean = v
                elif self.halt_signal == "mean_change":
                    d = float((batch_mean - prev_mean_t).norm().item())
                    ref = float(prev_mean_t.norm().item())
                    stalled = d / max(ref, 1e-8) < self.rel_eps
                elif self.halt_signal == "elite":
                    # Action-space elite-set stability. Fresh resampling each CEM
                    # iteration makes raw index overlap meaningless, so we count the
                    # fraction of current elites lying within delta of the previous
                    # elite set, delta = 0.5 * mean sampling std * sqrt(dim).
                    cur = topk_candidates.reshape(current_bs, self.topk, -1)
                    if prev_elites is not None:
                        delta = 0.5 * float(prev_var_t.mean().item()) * (cur.shape[-1] ** 0.5)
                        d = torch.cdist(cur, prev_elites)
                        frac = float((d.min(dim=2).values < delta).float().mean().item())
                        stalled = frac >= self.elite_thresh
                    prev_elites = cur
                elif self.halt_signal == "eli_sc":
                    # Self-calibrated elite-set overlap: halt when current
                    # elites sit as close to the previous elite set as they do
                    # to each other (cross-set NN distance < thresh * within-set
                    # NN distance). Scale-free: no absolute delta to tune.
                    cur = topk_candidates.reshape(current_bs, self.topk, -1)
                    if prev_elites is not None:
                        dc = torch.cdist(cur, prev_elites).min(dim=2).values
                        ds = torch.cdist(cur, cur)
                        ds.diagonal(dim1=1, dim2=2).fill_(float("inf"))
                        ds = ds.min(dim=2).values
                        crossd = float(dc.median().item())
                        selfd = float(ds.median().item())
                        stalled = crossd < self.elite_thresh * selfd
                    prev_elites = cur
                elif self.halt_signal == "best":
                    b = float(topk_vals.min().item())
                    if prev_cost_ema is not None:
                        stalled = (prev_cost_ema - b) / max(abs(prev_cost_ema), 1e-8) < self.rel_eps
                    prev_cost_ema = b
                else:  # cost | efe (EMA elite-mean descent)
                    if prev_cost_ema is not None:
                        rel_impr = (prev_cost_ema - cost_ema) / max(
                            abs(prev_cost_ema), 1e-8
                        )
                        cost_stalled = rel_impr < self.rel_eps
                        if self.halt_signal == "efe" and prev_epi_ema is not None:
                            epi_rel = abs(prev_epi_ema - epi_ema) / max(
                                abs(prev_epi_ema), 1e-8
                            )
                            stalled = cost_stalled and (epi_rel < self.epi_eps)
                        else:
                            stalled = cost_stalled
                    prev_cost_ema = cost_ema
                    prev_epi_ema = epi_ema
                if stalled is not None:
                    stall = stall + 1 if stalled else 0

                if step + 1 >= self.min_steps and stall >= self.patience:
                    steps_used = step + 1
                    halt_now = True

                if halt_now:
                    break

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            outputs["costs"].extend(final_batch_cost)
            outputs["iters"].append(steps_used)

            if self._log_path:
                row = {
                    "env": start_idx,
                    "steps_used": steps_used,
                    "first_elite": first_elite,
                    "final_elite": float(topk_vals.mean().item()),
                    "final_prag": last_prag,
                    "final_epi": last_epi,
                }
                if traj is not None:
                    row["traj"] = traj
                with open(self._log_path, "a") as f:
                    f.write(json.dumps(row) + "\n")

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]

        if self.callbacks:
            outputs["callbacks"] = {}
            for cb in self.callbacks:
                cb.end_solve()
                outputs["callbacks"][cb.output_key] = cb.history

        it = outputs["iters"]
        print(
            f"AdaptiveCEM[{self.halt_signal}] solve {time.time() - start_time:.2f}s | "
            f"iters mean {sum(it) / len(it):.1f}/{self.n_steps} "
            f"(min {min(it)}, max {max(it)})"
        )
        return outputs
