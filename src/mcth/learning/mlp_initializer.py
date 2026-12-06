"""Section 4.3.2 & Appendix Table 12: Offline-Trained PyTorch MLP Initial Solution Generator.

Architecture & Training Settings (strictly matching Appendix Table tab:learning_settings):
  - Model        : 2-hidden-layer MLP, width = 96 per hidden layer, GELU activation
  - Outputs      : Predicted normalized total cost V_hat and feasibility logit p_hat
  - Loss         : Cost MSE (on feasible candidates) + 0.05 * Feasibility BCE
  - Optimizer    : AdamW (lr = 0.001, weight_decay = 0.001)
  - Epochs       : Full-batch offline training (400 epochs, gradient norm clip = 5.0)
  - Random Seed  : 20261016

Online Speedup Mechanism:
  At solve time, `select_initial_solution_fast()` extracts lightweight O(1) candidate
  features without running simulation, scores all candidates in a single ~1 ms PyTorch
  forward pass, and simulates ONLY the top-K MLP-ranked candidates (~50-120 ms total) to
  construct a high-quality verified initial incumbent UB^0.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from mcth.data import Instance, SolveConfig, segments
from mcth.learning.candidates import (
    CandidateEvaluation,
    CandidateSpec,
    evaluate_candidate_fast,
    extract_raw_candidate_features,
    generate_candidate_grid,
    generate_candidate_specs,
)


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
    candidates_evaluated: int
    total_candidates: int
    train_loss_final: float


class CandidateRankingMLP:
    """Offline-trained PyTorch MLP that ranks candidate timetables to construct UB^0."""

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
        self.final_loss: float = 0.0

    def fit(self, samples: Sequence[CandidateEvaluation]) -> float:
        """Train the candidate-ranking MLP offline on evaluated candidate timetables."""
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
        self.final_loss = final_loss
        return final_loss

    def fit_instances(
        self,
        training_instances: Sequence[Instance],
        config: SolveConfig,
    ) -> float:
        """Offline training helper across a collection of training instances."""
        train_pool: list[CandidateEvaluation] = []
        for tr_inst in training_instances:
            train_pool.extend(generate_candidate_grid(tr_inst, config))
        return self.fit(train_pool)

    def score_feature_matrix(self, X_raw: np.ndarray) -> np.ndarray:
        """Return lower-is-better candidate scores from a pre-simulation feature matrix."""
        assert self.net is not None and self.feat_mean is not None and self.feat_std is not None
        X_norm = torch.from_numpy((X_raw.astype(np.float32) - self.feat_mean) / self.feat_std)
        with torch.no_grad():
            pred_cost_norm, pred_logit = self.net(X_norm)
            pred_cost = pred_cost_norm.numpy() * self.cost_std + self.cost_mean
            pred_prob = torch.sigmoid(pred_logit).numpy()
        return pred_cost + (1.0 - pred_prob) * max(1.0, self.cost_std * 5.0)

    def score_candidates(self, candidates: Sequence[CandidateEvaluation]) -> np.ndarray:
        """Return lower-is-better candidate scores for already-evaluated candidates."""
        X_raw = np.stack([c.feature_vector for c in candidates], axis=0).astype(np.float32)
        return self.score_feature_matrix(X_raw)

    def state_payload(self) -> dict[str, Any]:
        assert self.net is not None and self.feat_mean is not None and self.feat_std is not None
        return {
            "in_dim": int(self.feat_mean.shape[0]),
            "hidden_width": self.hidden_width,
            "state_dict": self.net.state_dict(),
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "cost_mean": self.cost_mean,
            "cost_std": self.cost_std,
            "final_loss": self.final_loss,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "CandidateRankingMLP":
        obj = cls(hidden_width=int(payload["hidden_width"]))
        obj.net = _CandidateMLPNet(in_dim=int(payload["in_dim"]), hidden_width=obj.hidden_width)
        obj.net.load_state_dict(payload["state_dict"])
        obj.net.eval()
        obj.feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
        obj.feat_std = np.asarray(payload["feat_std"], dtype=np.float32)
        obj.cost_mean = float(payload["cost_mean"])
        obj.cost_std = float(payload["cost_std"])
        obj.final_loss = float(payload.get("final_loss", 0.0))
        return obj


def select_initial_solution_fast(
    instance: Instance,
    config: SolveConfig,
    mlp: CandidateRankingMLP,
    top_k: int = 6,
) -> MLPInitSummary:
    """Online Phase 0 inference: rank all candidate specs in ~1 ms, simulate ONLY top-K."""
    summary = instance.demand_summary()
    specs: list[CandidateSpec] = generate_candidate_specs(instance, config)
    X_raw = np.stack(
        [extract_raw_candidate_features(instance, config, sp, summary=summary) for sp in specs],
        axis=0,
    )
    scores = mlp.score_feature_matrix(X_raw)
    order = np.argsort(scores)

    # Pre-group demand once for fast chronological evaluation of the top-K candidates
    arr_by_t: dict[int, list[tuple[int, int, float, tuple[int, ...]]]] = defaultdict(list)
    for o, d, m, mass in instance.demand:
        if mass > 1e-12:
            arr_by_t[m].append((o, d, mass, tuple(segments(o, d, instance.stations))))
    for m in arr_by_t:
        arr_by_t[m].sort(key=lambda r: (-len(r[3]), r[0], r[1]))

    feasible_found: list[CandidateEvaluation] = []
    evaluated = 0
    for idx in order:
        sp = specs[int(idx)]
        ev = evaluate_candidate_fast(
            instance, config, sp.headway, sp.offset, sp.init_cars, summary=summary, arr_by_t=arr_by_t
        )
        evaluated += 1
        if ev.feasible:
            feasible_found.append(ev)
        if len(feasible_found) >= top_k:
            break

    if not feasible_found:
        raise RuntimeError(f"No feasible candidate timetable found for instance {instance.code}.")

    best = min(feasible_found, key=lambda c: c.total_cost)
    return MLPInitSummary(
        best_candidate=best,
        ranked_top_k=len(feasible_found),
        candidates_evaluated=evaluated,
        total_candidates=len(specs),
        train_loss_final=mlp.final_loss,
    )


def train_and_select_initial_solution(
    instance: Instance,
    config: SolveConfig,
    training_instances: Sequence[Instance] | None = None,
    epochs: int = 400,
    top_k: int = 6,
) -> MLPInitSummary:
    """Convenience end-to-end wrapper: train MLP on training instances, then select UB^0."""
    mlp = CandidateRankingMLP(epochs=epochs)
    if training_instances:
        mlp.fit_instances(training_instances, config)
        return select_initial_solution_fast(instance, config, mlp, top_k=top_k)

    # Standalone fallback when no separate training instances are supplied
    test_candidates = generate_candidate_grid(instance, config)
    mlp.fit(test_candidates)
    scores = mlp.score_candidates(test_candidates)
    order = np.argsort(scores)
    feasible_ranked = [test_candidates[int(i)] for i in order if test_candidates[int(i)].feasible]
    if not feasible_ranked:
        raise RuntimeError(f"No feasible candidate timetable found for instance {instance.code}.")
    k = min(top_k, len(feasible_ranked))
    best = min(feasible_ranked[:k], key=lambda c: c.total_cost)
    return MLPInitSummary(
        best_candidate=best,
        ranked_top_k=k,
        candidates_evaluated=len(test_candidates),
        total_candidates=len(test_candidates),
        train_loss_final=mlp.final_loss,
    )
