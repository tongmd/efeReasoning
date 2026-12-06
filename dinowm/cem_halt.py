"""Adaptive-depth CEM for DINO-WM: adaCost/dEFE halting + optional EFE cost.

Port of the reference AdaptiveCEMSolver (halt_signal="cost" branch + EMA) to
the dino_wm planning stack. Drop-in: cp to <repo>/planning/cem_halt.py, hydra
target `planning.cem_halt.CEMHaltPlanner` (planning/__init__.py is empty, no
registration needed).

Modes (all config-switchable, see conf/planner/cem_halt.yaml):

* fixed-depth (halt=false): parent CEMPlanner loop with the all-success early
  break REMOVED (cem.py:131-132) so runs can overshoot for overthinking
  curves; logs per-iteration best-elite and mean-elite cost per trajectory
  into logs.json via BasePlanner.dump_logs.

* halt (halt=true): per-trajectory adaCost rule on the EMA of the MEAN elite
  cost c_t (= topk score mean, computed on the candidates of the current
  iteration, before the distribution update):
      ema_1 = c_1                                   (init at first iteration)
      ema_t = ema_alpha * c_t + (1-ema_alpha) * ema_{t-1}
      r_t   = (ema_{t-1} - ema_t) / max(|ema_{t-1}|, 1e-8)
  Halt a trajectory when r_t < eps for `patience` CONSECUTIVE iterations AND
  t >= n_min (t is 1-indexed). Frozen trajectories skip further sampling and
  distribution updates entirely; halt iteration is recorded per trajectory.
  Current best plan (mu at freeze time) is kept.

* EFE cost (K>1): K MC-dropout rollouts of the frozen world model — ONLY
  nn.Dropout modules inside wm.predictor are flipped to train mode
  (models/vit.py has Dropout in Attention, FeedForward and emb_dropout;
  trained with dropout=0.1 per conf/predictor/vit.yaml, so MC dropout is
  well-defined). Rollouts are looped, not batched, to bound memory.
      pragmatic = mean_k objective_fn(z_rollout_k, z_goal)        (n_samples,)
      epistemic = Var_k[final-step visual latent].mean(patches, dims)
      score     = pragmatic - beta * epistemic
  Degeneracy guarantees (paper requirement):
    - beta=0, K>1: reduces to the plain mean cost over K stochastic rollouts.
    - K=1 (dropout off), beta=0: bit-identical to CEMPlanner. The parent's
      global-CPU torch.randn(...).to(device) sampling call order is preserved
      exactly in that path, and no arithmetic is applied on top of
      objective_fn. (MC dropout draws from the CUDA RNG stream, so even with
      K>1 the candidate sampling stream on the CPU generator is untouched.)

Also logged per iteration: mean epistemic over elites and over all samples
(epistemic drift diagnostic).
"""

import numpy as np
import torch
import torch.nn as nn
from einops import repeat

from utils import move_to_device
from .cem import CEMPlanner


class CEMHaltPlanner(CEMPlanner):
    """CEMPlanner with adaCost/dEFE halting and optional MC-dropout EFE cost.

    Extra args on top of CEMPlanner (all come from conf/planner/cem_halt.yaml):
        halt: False = fixed-depth mode (opt_steps iterations, no success
            break); True = adaCost halting (opt_steps acts as max depth).
        eps: stall threshold on the relative improvement of the cost EMA.
        n_min: never halt a trajectory before this (1-indexed) iteration.
        patience: consecutive stalled iterations required to halt.
        ema_alpha: EMA weight of the NEW observation (0.5 per protocol).
        K: number of MC-dropout rollouts per candidate set (1 = deterministic).
        beta: epistemic bonus weight; score = pragmatic - beta * epistemic.
        log_every: dump per-iteration cost logs every N iterations (final
            iteration and halt events are always dumped).
        success_break: restore the parent's all-success early break (parity
            tests only; keep False for overthinking curves).
    """

    def __init__(
        self,
        halt=False,
        eps=1e-2,
        n_min=3,
        patience=2,
        ema_alpha=0.5,
        K=1,
        beta=0.0,
        log_every=1,
        success_break=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.halt = bool(halt)
        self.eps = float(eps)
        self.n_min = int(n_min)
        self.patience = int(patience)
        self.ema_alpha = float(ema_alpha)
        self.K = int(K)
        self.beta = float(beta)
        self.log_every = int(log_every)
        self.success_break = bool(success_break)

    # ------------------------------------------------------------------
    # EFE cost
    # ------------------------------------------------------------------
    def _set_mc_dropout(self, enabled):
        """Flip ONLY nn.Dropout modules inside the predictor (protocol)."""
        for m in self.wm.predictor.modules():
            if isinstance(m, nn.Dropout):
                m.train(enabled)

    def _score(self, cur_trans_obs_0, cur_z_obs_g, action):
        """Score one trajectory's candidate set.

        Returns:
            score:     (num_samples,) tensor to be minimized
            pragmatic: (num_samples,) or None in the K=1 degenerate path
            epistemic: (num_samples,) or None in the K=1 degenerate path
        """
        if self.K == 1:
            # Degenerate path: single deterministic rollout, dropout modules
            # untouched, objective returned as-is -> bit-identical to
            # CEMPlanner (cem.py:107-113).
            with torch.no_grad():
                i_z_obses, _ = self.wm.rollout(obs_0=cur_trans_obs_0, act=action)
            loss = self.objective_fn(i_z_obses, cur_z_obs_g)
            return loss, None, None

        self._set_mc_dropout(True)
        k_losses, k_finals = [], []
        with torch.no_grad():
            for _ in range(self.K):  # loop K rollouts to bound memory
                i_z_obses, _ = self.wm.rollout(obs_0=cur_trans_obs_0, act=action)
                k_losses.append(self.objective_fn(i_z_obses, cur_z_obs_g))
                # final-step visual latent (separate_emb already strips
                # proprio/action dims): (num_samples, patches, dim)
                k_finals.append(i_z_obses["visual"][:, -1])
        # evaluator env-eval and the next planner iteration must see the
        # deterministic model again
        self._set_mc_dropout(False)

        pragmatic = torch.stack(k_losses, dim=0).mean(dim=0)
        finals = torch.stack(k_finals, dim=0)  # (K, n, patches, dim)
        epistemic = finals.var(dim=0, unbiased=False).mean(dim=(1, 2))
        score = pragmatic - self.beta * epistemic
        return score, pragmatic, epistemic

    # ------------------------------------------------------------------
    # planning loop
    # ------------------------------------------------------------------
    def plan(self, obs_0, obs_g, actions=None):
        """
        Args:
            actions: normalized warm-start actions (B, T<=horizon, action_dim)
        Returns:
            mu: (B, horizon, action_dim), action_len = inf (all actions valid)
        """
        trans_obs_0 = move_to_device(
            self.preprocessor.transform_obs(obs_0), self.device
        )
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(obs_g), self.device
        )
        z_obs_g = self.wm.encode_obs(trans_obs_g)

        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        n_evals = mu.shape[0]

        # Deterministic base model. The released dino_wm checkpoints are
        # pickled after val() (train.py saves post-val, val() calls
        # model.eval()), so this is a no-op there; it consumes no RNG, so
        # parity with CEMPlanner is unaffected either way.
        self.wm.eval()

        # per-trajectory halting state
        ema = [None] * n_evals
        stall = [0] * n_evals
        halted = [False] * n_evals
        halt_iter = [None] * n_evals
        iters_run = 0

        for i in range(self.opt_steps):
            best_elite = [None] * n_evals
            mean_elite = [None] * n_evals
            prag_elite = [None] * n_evals
            epi_elite = [None] * n_evals
            epi_all = [None] * n_evals
            newly_halted = False

            for traj in range(n_evals):
                if self.halt and halted[traj]:
                    continue  # frozen: skip sampling and updates entirely

                cur_trans_obs_0 = {
                    key: repeat(
                        arr[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples
                    )
                    for key, arr in trans_obs_0.items()
                }
                cur_z_obs_g = {
                    key: repeat(
                        arr[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples
                    )
                    for key, arr in z_obs_g.items()
                }
                # EXACT parent sampling call (cem.py:99-106): global CPU RNG,
                # then .to(device). Do not reorder or add draws before this —
                # the K=1/beta=0 bit-identity check depends on it.
                action = (
                    torch.randn(self.num_samples, self.horizon, self.action_dim).to(
                        self.device
                    )
                    * sigma[traj]
                    + mu[traj]
                )
                action[0] = mu[traj]  # optional: make the first one mu itself

                score, pragmatic, epistemic = self._score(
                    cur_trans_obs_0, cur_z_obs_g, action
                )

                topk_idx = torch.argsort(score)[: self.topk]
                topk_action = action[topk_idx]
                mu[traj] = topk_action.mean(dim=0)
                sigma[traj] = topk_action.std(dim=0)

                best_elite[traj] = score[topk_idx[0]].item()
                mean_elite[traj] = score[topk_idx].mean().item()
                if epistemic is not None:
                    prag_elite[traj] = pragmatic[topk_idx].mean().item()
                    epi_elite[traj] = epistemic[topk_idx].mean().item()
                    epi_all[traj] = epistemic.mean().item()

                # ---- adaCost halting (reference: AdaptiveCEMSolver,
                # halt_signal="cost": EMA of the elite-mean cost) ----
                if self.halt:
                    c = mean_elite[traj]
                    if ema[traj] is None:
                        ema[traj] = c  # ema_0 = c_0
                    else:
                        prev = ema[traj]
                        ema[traj] = self.ema_alpha * c + (1.0 - self.ema_alpha) * prev
                        r = (prev - ema[traj]) / max(abs(prev), 1e-8)
                        stall[traj] = stall[traj] + 1 if r < self.eps else 0
                    if (i + 1) >= self.n_min and stall[traj] >= self.patience:
                        halted[traj] = True
                        halt_iter[traj] = i + 1
                        newly_halted = True

            iters_run = i + 1

            # wandb parity with parent (mean of per-traj best elite cost)
            active_best = [b for b in best_elite if b is not None]
            if active_best:
                self.wandb_run.log(
                    {
                        f"{self.logging_prefix}/loss": float(np.mean(active_best)),
                        "step": i + 1,
                    }
                )

            if (
                (i + 1) % self.log_every == 0
                or (i + 1) == self.opt_steps
                or newly_halted
            ):
                self.dump_logs(
                    {
                        "step": i + 1,
                        f"{self.logging_prefix}/best_elite_cost": best_elite,
                        f"{self.logging_prefix}/mean_elite_cost": mean_elite,
                        f"{self.logging_prefix}/pragmatic_elite_mean": prag_elite,
                        f"{self.logging_prefix}/epistemic_elite_mean": epi_elite,
                        f"{self.logging_prefix}/epistemic_all_mean": epi_all,
                        f"{self.logging_prefix}/active": [
                            not (self.halt and h) for h in halted
                        ],
                    }
                )

            # per-iteration env eval (success-vs-depth curve); NO all-success
            # break unless success_break=true (parity tests only)
            if self.evaluator is not None and i % self.eval_every == 0:
                logs, successes, _, _ = self.evaluator.eval_actions(
                    mu, filename=f"{self.logging_prefix}_output_{i+1}"
                )
                logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
                logs.update({"step": i + 1})
                self.wandb_run.log(logs)
                self.dump_logs(logs)
                if self.success_break and np.all(successes):
                    break

            if self.halt and all(halted):
                break

        if self.halt:
            # trajectories that never stalled ran the full budget
            halt_iter = [h if h is not None else iters_run for h in halt_iter]
            self.dump_logs(
                {
                    f"{self.logging_prefix}/halt_iters": halt_iter,
                    f"{self.logging_prefix}/mean_halt_iter": float(np.mean(halt_iter)),
                    f"{self.logging_prefix}/iters_run": iters_run,
                }
            )
            print(
                f"CEMHalt[adaCost] iters mean {np.mean(halt_iter):.1f}/{self.opt_steps}"
                f" (min {min(halt_iter)}, max {max(halt_iter)})"
            )
        else:
            self.dump_logs({f"{self.logging_prefix}/iters_run": iters_run})

        return mu, np.full(n_evals, np.inf)  # all actions are valid
