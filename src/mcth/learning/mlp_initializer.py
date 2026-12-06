"""Section 4.3.2 & Appendix Table 12: PyTorch MLP Initial Feasible Solution Generator.

Architecture & Training Settings (strictly matching Appendix Table tab:learning_settings):
  - Model        : 2-hidden-layer MLP, width = 96 per hidden layer, GELU activation
  - Outputs      : Predicted normalized total cost V_hat and feasibility logit p_hat
  - Loss         : Cost MSE (on feasible candidates) + 0.05 * Feasibility BCE
  - Optimizer    : AdamW (lr = 0.001, weight_decay = 0.001)
  - Epochs       : Full-batch training (default 400 epochs, gradient norm clip = 5.0)
  - Random Seed  : 20261016
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from mcth.data import Instance, SolveConfig
from mcth.learning.candidates import CandidateEvaluation, generate_candidate_grid


class _CandidateMLPNet(nn.Module):
    """2-layer 96-unit GELU MLP predicting (normalized_cost, feasibility_logit)."""

    def __init__(self, in_dim: int, hidden_width: int = 96) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
        )
        self.cost_head = nn.Linear(hidden_width, 1)
        self.feas_head = nn.Linear(hidden_width, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.cost_head(h).squeeze(-1), self.feas_head(h).squeeze(-1)


@dataclass
class MLPInitSummary:
    best_candidate: CandidateEvaluation
    ranked_top_k: int
    train_loss_final: float


class CandidateRankingMLP:
    """Supervised PyTorch MLP that ranks candidate timetables to construct UB^0."""

    def __init__(
        self,
        hidden_width: int = 96,
        lr: float = 0.001,
        weight_decay: float = 0.001,
        feas_loss_weight: float = 0.05,
        epochs: int = 400,
        grad_clip: float = 5.0,
        seed: int = 20261016,
    ) -> None:
        self.hidden_width = hidden_width
        self.lr = lr
        self.weight_decay = weight_decay
        self.feas_loss_weight = feas_loss_weight
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.seed = seed

        self.net: _CandidateMLPNet | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.cost_mean: float = 0.0
        self.cost_std: float = 1.0

    def fit(self, samples: Sequence[CandidateEvaluation]) -> float:
        """Train the candidate-ranking MLP on offline evaluated candidate timetables."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_raw = np.stack([s.feature_vector for s in samples], axis=0).astype(np.float32)
        y_feas = np.array([1.0 if s.feasible else 0.0 for s in samples], dtype=np.float32)
        feas_mask = y_feas > 0.5
        feas_costs = np.array([s.total_cost for s in samples if s.feasible], dtype=np.float32)

        self.feat_mean = X_raw.mean(axis=0)
        self.feat_std = np.where(X_raw.std(axis=0) > 1e-6, X_raw.std(axis=0), 1.0)
        self.cost_mean = float(feas_costs.mean()) if len(feas_costs) else 0.0
        self.cost_std = float(feas_costs.std()) if len(feas_costs) and feas_costs.std() > 1e-6 else 1.0

        X_norm = torch.from_numpy((X_raw - self.feat_mean) / self.feat_std)
        t_feas = torch.from_numpy(y_feas)
        t_mask = torch.from_numpy(feas_mask)
        raw_costs = np.array([s.total_cost if s.feasible else self.cost_mean for s in samples], dtype=np.float32)
        t_cost = torch.from_numpy((raw_costs - self.cost_mean) / self.cost_std)

        self.net = _CandidateMLPNet(in_dim=X_raw.shape[1], hidden_width=self.hidden_width)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bce = nn.BCEWithLogitsLoss()
        mse = nn.MSELoss()

        final_loss = 0.0
        self.net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            pred_cost, pred_logit = self.net(X_norm)
            loss_feas = bce(pred_logit, t_feas)
            loss_cost = mse(pred_cost[t_mask], t_cost[t_mask]) if t_mask.any() else torch.tensor(0.0)
            loss = loss_cost + self.feas_loss_weight * loss_feas
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            optimizer.step()
            final_loss = float(loss.item())

        self.net.eval()
        return final_loss

    def score_candidates(self, candidates: Sequence[CandidateEvaluation]) -> np.ndarray:
        """Return lower-is-better candidate scores combining predicted cost and feasibility."""
        assert self.net is not None and self.feat_mean is not None and self.feat_std is not None
        X_raw = np.stack([c.feature_vector for c in candidates], axis=0).astype(np.float32)
        X_norm = torch.from_numpy((X_raw - self.feat_mean) / self.feat_std)
        with torch.no_grad():
            pred_cost_norm, pred_logit = self.net(X_norm)
            pred_cost = pred_cost_norm.numpy() * self.cost_std + self.cost_mean
            pred_prob = torch.sigmoid(pred_logit).numpy()
        # Penalize predicted infeasible candidates smoothly
        return pred_cost + (1.0 - pred_prob) * max(1.0, self.cost_std * 5.0)


def train_and_select_initial_solution(
    instance: Instance,
    config: SolveConfig,
    training_instances: Sequence[Instance] | None = None,
    epochs: int = 400,
) -> MLPInitSummary:
    """End-to-end Section 4.3.2 workflow: train MLP, rank candidates, return best UB^0.

    If `training_instances` is None, uses a self-contained candidate pool from `instance`
    (appropriate for standalone demos and unit tests). In multi-instance benchmarks, pass
    offline training instances disjoint from the test instance.
    """
    train_pool: list[CandidateEvaluation] = []
    if training_instances:
        for tr_inst in training_instances:
            train_pool.extend(generate_candidate_grid(tr_inst, config))
        test_candidates = generate_candidate_grid(instance, config)
    else:
        test_candidates = generate_candidate_grid(instance, config)
        train_pool = test_candidates

    mlp = CandidateRankingMLP(epochs=epochs)
    final_loss = mlp.fit(train_pool)
    scores = mlp.score_candidates(test_candidates)
    order = np.argsort(scores)

    feasible_ranked = [test_candidates[int(i)] for i in order if test_candidates[int(i)].feasible]
    if not feasible_ranked:
        raise RuntimeError(f"No feasible candidate timetable found for instance {instance.code}.")

    # Inspect the top-ranked feasible candidates and select the best exact UB^0
    top_k = min(10, len(feasible_ranked))
    best = min(feasible_ranked[:top_k], key=lambda c: c.total_cost)
    return MLPInitSummary(best_candidate=best, ranked_top_k=top_k, train_loss_final=final_loss)
