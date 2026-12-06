"""EFE cost evaluator: pragmatic (GoalMSE) - beta * epistemic (MC-dropout disagreement).

v2: always computes the epistemic term when K > 1 (even at beta=0) and stashes
detached per-candidate components on the evaluator (`last_pragmatic`,
`last_epistemic`), so solvers can consume the full EFE signal — e.g. for
epistemic-aware adaptive halting — independently of whether the epistemic
term is applied to the planning cost itself.
"""

import torch

from stable_worldmodel.planning import ShootingCostEvaluator


class EFECostEvaluator(ShootingCostEvaluator):
    """Expected-free-energy cost: objective(mean rollout) - beta * disagreement.

    Args:
        model: World model providing ``encode``/``rollout`` (LeWM-style).
        objective: Pragmatic term applied to the mean rollout (e.g. GoalMSE).
        K: Number of MC-dropout rollouts for the epistemic estimate.
        beta: Weight of the epistemic bonus in the planning cost. beta=0 keeps
            the cost purely pragmatic while the epistemic signal is still
            computed (K>1) and exposed via ``last_epistemic``.
        mc_dropout: Enable dropout in the predictor during rollouts.
    """

    def __init__(self, model, objective, K=4, beta=1.0, mc_dropout=True,
                 norm_beta=False, dropout_p=None, **kw):
        super().__init__(model, objective, **kw)
        self.K = int(K)
        self.beta = float(beta)
        self.mc_dropout = bool(mc_dropout)
        self.norm_beta = bool(norm_beta)  # beta as dimensionless mixing ratio
        if dropout_p is not None:  # MC-dropout rate sensitivity override
            for m in self.model.predictor.modules():
                if m.__class__.__name__ == "Dropout":
                    m.p = float(dropout_p)
        self.last_pragmatic = None  # (B, S) detached, set on each get_cost
        self.last_epistemic = None  # (B, S) detached, zeros when K == 1

    def get_cost(self, info_dict, action_candidates):
        if self.encode_goal is not None and "goal_emb" not in info_dict:
            info_dict["goal_emb"] = self.encode_goal(self.model, info_dict)

        needs_grad = action_candidates.requires_grad
        ctx = torch.enable_grad() if needs_grad else torch.no_grad()

        # Dropout on in the predictor only (BatchNorm elsewhere stays in eval).
        if self.mc_dropout:
            self.model.predictor.train()
        preds = []
        try:
            with ctx:
                for _ in range(max(self.K, 1)):
                    d = dict(info_dict)  # shallow copy; rollout writes keys
                    d.pop("predicted_emb", None)
                    d = self.model.rollout(d, action_candidates)
                    preds.append(d["predicted_emb"])
                    # cache the (deterministic) encoder output for later passes
                    if "emb" not in info_dict and "emb" in d:
                        info_dict["emb"] = d["emb"]
        finally:
            if self.mc_dropout:
                self.model.predictor.eval()

        stacked = torch.stack(preds, dim=0)  # (K, B, S, T, D)
        info_dict["predicted_emb"] = stacked.mean(dim=0)
        info_dict["action_candidates"] = action_candidates
        pragmatic = self.objective(info_dict)  # (B, S)

        if len(preds) > 1:
            # variance across K at the final step, summed over (T=1, D) -> (B, S)
            epistemic = (
                stacked[..., -1:, :]
                .var(dim=0, unbiased=False)
                .sum(dim=tuple(range(2, stacked.ndim - 1)))
            )
        else:
            epistemic = torch.zeros_like(pragmatic)

        self.last_pragmatic = pragmatic.detach()
        self.last_epistemic = epistemic.detach()

        import os

        if os.environ.get("EFE_DEBUG"):
            print(
                f"[EFE] pragmatic {pragmatic.mean().item():.4f} "
                f"| epistemic {epistemic.mean().item():.6f}"
            )

        if self.beta != 0.0:
            beta = self.beta
            if self.norm_beta:
                # dimensionless: beta=1 => epistemic contributes at pragmatic magnitude
                scale = pragmatic.detach().abs().mean() / epistemic.detach().abs().mean().clamp_min(1e-12)
                beta = self.beta * float(scale)
            return pragmatic - beta * epistemic
        return pragmatic
