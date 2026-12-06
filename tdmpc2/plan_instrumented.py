"""Instrumented TD-MPC2 MPPI planner for the adaptive-depth (adaCost/dEFE) protocol.

Third world-model family for the paper. Thinking depth = MPPI refinement
iterations under the frozen TD-MPC2 world model (upstream `_plan`,
tdmpc2/tdmpc2.py:139-207 @ commit 8bbc14e).

Adds, without changing upstream semantics:
  1. Per-iteration elite-value trace (mean + max elite value). NOTE: TD-MPC2
     values are RETURNS (higher = better); the paper's stall rule operates on
     cost = -value.
  2. adaCost halting (protocol semantics, mirrors AdaptiveCEMSolver
     halt_signal="cost" branch in lewm/adaptive_solver.py):
       c_t   = mean of elite costs = -mean(elite score)
       ema_t = alpha*c_t + (1-alpha)*ema_{t-1},  alpha=0.5, ema_0 = c_0
       r_t   = (ema_{t-1} - ema_t) / max(|ema_{t-1}|, 1e-8)
       halt when r_t < eps for p=2 consecutive iterations AND t >= n_min=3
     Fixed-depth sweeps use the same code path with halting off and
     max_iterations set to the grid value.
  3. Epistemic signal: disagreement (std) across the num_q=5 Q-heads of the
     terminal value bootstrap, averaged over elites, logged per iteration.
     Optional EFE scoring arm: score = value + beta * epistemic. Sign note:
     value is MAXIMIZED, so +beta = uncertainty BONUS (mirrors the paper's
     positive-beta arm); -beta = uncertainty penalty (risk-averse arm).

DEGENERACY GUARANTEE (verified by construction; runtime check provided):
  halting off + beta == 0 + max_iterations == cfg.iterations reproduces
  upstream `_plan()` BITWISE. All instrumentation is RNG-free; the one RNG
  call hidden inside upstream `model.Q(..., return_type='avg')`
  (common/world_model.py:212, `torch.randperm(num_q)`) is replicated
  explicitly at the same position in the RNG stream, and the value is
  computed from the same two subsampled heads. Sampling call order per plan:
    [pi rollout: horizon x randn_like] ->
    per iteration: [randn(candidates), pi(z_H): randn_like, randperm(num_q)] ->
    [gumbel exponential_] -> [optional exploration randn if not eval_mode]
  identical to upstream. Use `verify_degeneracy(agent, obs)` on the GPU box.

Requires cfg.compile=False (halting has a data-dependent break; also keeps
the eager code path diffable against upstream).

Usage:
    sys.path: <repo>/tdmpc2 (inner package dir) must be importable.
    from plan_instrumented import InstrumentedTDMPC2
    agent = InstrumentedTDMPC2(cfg); agent.load(ckpt)
    agent.configure_planner(halt_enabled=True, halt_eps=1e-2, efe_beta=0.0)
    ... agent.act(obs, t0=..., eval_mode=True) ...
    trace = agent.last_plan_info  # per-plan-call dict
"""

import torch

from common import math
from tdmpc2 import TDMPC2


class InstrumentedTDMPC2(TDMPC2):
    """TD-MPC2 with per-iteration planner tracing, adaCost halting and an
    optional beta-weighted EFE scoring arm. See module docstring."""

    def __init__(self, cfg):
        assert not cfg.compile, (
            'InstrumentedTDMPC2 requires cfg.compile=False '
            '(data-dependent halting break; eager path must diff cleanly).'
        )
        super().__init__(cfg)
        # NOTE: super().__init__ applies the upstream heuristic
        # `cfg.iterations += 2*int(action_dim >= 20)` (tdmpc2.py:35); for
        # DMControl this bumps humanoid (21) and dog (38) from 6 to 8.
        # `max_iterations` below OVERRIDES the post-heuristic value when set.
        self.halt_enabled = False
        self.halt_eps = 1e-2
        self.halt_patience = 2
        self.halt_min_iters = 3
        self.halt_ema_alpha = 0.5
        self.efe_beta = 0.0
        self.max_iterations = None  # None -> cfg.iterations (post-heuristic)
        self.last_plan_info = None

    def configure_planner(self, halt_enabled=False, halt_eps=1e-2,
                          halt_patience=2, halt_min_iters=3,
                          halt_ema_alpha=0.5, efe_beta=0.0,
                          max_iterations=None):
        self.halt_enabled = bool(halt_enabled)
        self.halt_eps = float(halt_eps)
        self.halt_patience = int(halt_patience)
        self.halt_min_iters = int(halt_min_iters)
        self.halt_ema_alpha = float(halt_ema_alpha)
        self.efe_beta = float(efe_beta)
        self.max_iterations = max_iterations

    @torch.no_grad()
    def _estimate_value_traced(self, z, actions, task):
        """Mirror of TDMPC2._estimate_value (tdmpc2.py:123-137) that also
        returns the per-sample epistemic signal.

        Returns:
            value:     [num_samples, 1] — bitwise-identical to upstream
                       (same 2-head random subsample average).
            epistemic: [num_samples, 1] — std over ALL num_q Q-heads of the
                       terminal bootstrap, propagated with the same
                       discount*(1-termination) weighting as the value term.
        """
        G, discount = 0, 1
        termination = torch.zeros(self.cfg.num_samples, 1, dtype=torch.float32, device=z.device)
        for t in range(self.cfg.horizon):
            reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
            z = self.model.next(z, actions[t], task)
            G = G + discount * (1 - termination) * reward
            discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
            discount = discount * discount_update
            if self.cfg.episodic:
                termination = torch.clip(termination + (self.model.termination(z, task) > 0.5).float(), max=1.)
        action, _ = self.model.pi(z, task)  # consumes randn_like, same as upstream tdmpc2.py:136
        # Replicate model.Q(z, action, task, return_type='avg')
        # (common/world_model.py:186-216) while exposing all heads:
        qs_all = self.model.Q(z, action, task, return_type='all')  # [num_q, N, num_bins]; RNG-free
        qidx = torch.randperm(self.cfg.num_q, device=qs_all.device)[:2]  # == world_model.py:212 RNG draw
        Q_avg = math.two_hot_inv(qs_all[qidx], self.cfg).sum(0) / 2     # == return_type='avg'
        value = G + discount * (1 - termination) * Q_avg
        Q_heads = math.two_hot_inv(qs_all, self.cfg)                    # [num_q, N, 1]; RNG-free
        epistemic = discount * (1 - termination) * Q_heads.std(dim=0)   # [N, 1]
        return value, epistemic

    @torch.no_grad()
    def _plan(self, obs, t0=False, eval_mode=False, task=None):
        """Verbatim upstream TDMPC2._plan (tdmpc2.py:139-207) + instrumentation.
        Instrumented lines are marked  # <<< ; everything else is unchanged."""
        # Sample policy trajectories
        z = self.model.encode(obs, task)
        if self.cfg.num_pi_trajs > 0:
            pi_actions = torch.empty(self.cfg.horizon, self.cfg.num_pi_trajs, self.cfg.action_dim, device=self.device)
            _z = z.repeat(self.cfg.num_pi_trajs, 1)
            for t in range(self.cfg.horizon - 1):
                pi_actions[t], _ = self.model.pi(_z, task)
                _z = self.model.next(_z, pi_actions[t], task)
            pi_actions[-1], _ = self.model.pi(_z, task)

        # Initialize state and parameters
        z = z.repeat(self.cfg.num_samples, 1)
        mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
        std = torch.full((self.cfg.horizon, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float, device=self.device)
        if not t0:
            mean[:-1] = self._prev_mean[1:]
        actions = torch.empty(self.cfg.horizon, self.cfg.num_samples, self.cfg.action_dim, device=self.device)
        if self.cfg.num_pi_trajs > 0:
            actions[:, :self.cfg.num_pi_trajs] = pi_actions

        # <<< instrumentation state
        max_iters = int(self.max_iterations) if self.max_iterations is not None else int(self.cfg.iterations)
        trace_val_mean, trace_val_max, trace_epi = [], [], []
        cost_ema, prev_cost_ema, stall = None, None, 0
        iters_used, halted = max_iters, False
        beta = self.efe_beta
        # >>>

        # Iterate MPPI
        for it in range(max_iters):

            # Sample actions
            r = torch.randn(self.cfg.horizon, self.cfg.num_samples - self.cfg.num_pi_trajs, self.cfg.action_dim, device=std.device)
            actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
            actions_sample = actions_sample.clamp(-1, 1)
            actions[:, self.cfg.num_pi_trajs:] = actions_sample
            if self.cfg.multitask:
                actions = actions * self.model._action_masks[task]

            # Compute elite actions
            value, epistemic = self._estimate_value_traced(z, actions, task)  # <<< value == upstream bitwise
            value = value.nan_to_num(0)
            if beta != 0.0:  # <<< EFE arm: uncertainty bonus (+beta) / penalty (-beta)
                score_value = value + beta * epistemic.nan_to_num(0)
            else:            # <<< beta == 0: EXACT upstream selection tensor
                score_value = value
            elite_idxs = torch.topk(score_value.squeeze(1), self.cfg.num_elites, dim=0).indices
            elite_score = score_value[elite_idxs]        # == value[elite_idxs] when beta == 0
            elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]

            # <<< per-iteration trace (RNG-free; values are returns, higher=better)
            trace_val_mean.append(float(elite_value.mean()))
            trace_val_max.append(float(elite_value.max()))
            trace_epi.append(float(epistemic[elite_idxs].mean()))
            # >>>

            # Update parameters (upstream uses elite_value; elite_score == elite_value when beta == 0)
            max_value = elite_score.max(0).values
            score = torch.exp(self.cfg.temperature * (elite_score - max_value))
            score = score / score.sum(0)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
            std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1) / (score.sum(0) + 1e-9)).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)
            if self.cfg.multitask:
                mean = mean * self.model._action_masks[task]
                std = std * self.model._action_masks[task]

            # <<< adaCost halting (== AdaptiveCEMSolver "cost" branch, adaptive_solver.py:244-267)
            c_t = -trace_val_mean[-1] if beta == 0.0 else -float(elite_score.mean())  # cost = -score
            a_ema = self.halt_ema_alpha
            new_ema = c_t if cost_ema is None else a_ema * c_t + (1 - a_ema) * cost_ema
            cost_ema = new_ema
            if self.halt_enabled:
                stalled = None
                if prev_cost_ema is not None:
                    rel_impr = (prev_cost_ema - cost_ema) / max(abs(prev_cost_ema), 1e-8)
                    stalled = rel_impr < self.halt_eps
                if stalled is not None:
                    stall = stall + 1 if stalled else 0
                prev_cost_ema = cost_ema
                if it + 1 >= self.halt_min_iters and stall >= self.halt_patience:
                    iters_used = it + 1
                    halted = True
                    break
            else:
                prev_cost_ema = cost_ema
            # >>>

        # Select action
        rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
        actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
        a, std = actions[0], std[0]
        if not eval_mode:
            a = a + std * torch.randn(self.cfg.action_dim, device=std.device)
        self._prev_mean.copy_(mean)

        # <<< expose per-call trace
        self.last_plan_info = {
            'iters_used': iters_used,
            'halted': halted,
            'max_iters': max_iters,
            'elite_value_mean': trace_val_mean,   # returns, higher=better
            'elite_value_max': trace_val_max,
            'epistemic_mean': trace_epi,          # Q-head std over elites
        }
        # >>>
        return a.clamp(-1, 1)


def instrument(agent):
    """Monkey-patch an existing TDMPC2 instance in place (alternative to the
    subclass, e.g. when the agent is constructed by third-party code)."""
    assert not agent.cfg.compile, 'requires cfg.compile=False'
    agent.halt_enabled = False
    agent.halt_eps = 1e-2
    agent.halt_patience = 2
    agent.halt_min_iters = 3
    agent.halt_ema_alpha = 0.5
    agent.efe_beta = 0.0
    agent.max_iterations = None
    agent.last_plan_info = None
    agent.configure_planner = InstrumentedTDMPC2.configure_planner.__get__(agent)
    agent._estimate_value_traced = InstrumentedTDMPC2._estimate_value_traced.__get__(agent)
    agent._plan = InstrumentedTDMPC2._plan.__get__(agent)
    agent._plan_val = None  # bust the cached `plan` property (tdmpc2.py:46-56)
    return agent


@torch.no_grad()
def verify_degeneracy(agent, obs, t0=True, task=None):
    """Runtime bitwise check that halting-off + beta=0 == upstream _plan().
    Snapshots/restores RNG state and the _prev_mean warm-start buffer so both
    code paths see identical inputs. GPU required (model on cuda:0).
    Returns max |diff| (must be exactly 0.0)."""
    assert not agent.halt_enabled and agent.efe_beta == 0.0
    assert agent.max_iterations in (None, agent.cfg.iterations)
    obs = obs.to(agent.device, non_blocking=True).unsqueeze(0)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    prev_mean = agent._prev_mean.clone()

    a_up = TDMPC2._plan(agent, obs, t0=t0, eval_mode=True, task=task)
    pm_up = agent._prev_mean.clone()

    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_state)
    agent._prev_mean.copy_(prev_mean)
    a_in = InstrumentedTDMPC2._plan(agent, obs, t0=t0, eval_mode=True, task=task)

    diff = float((a_up - a_in).abs().max())
    pm_diff = float((pm_up - agent._prev_mean).abs().max())
    assert torch.equal(a_up, a_in), f'action mismatch: max|diff|={diff}'
    assert pm_diff == 0.0, f'_prev_mean mismatch: {pm_diff}'
    return diff
