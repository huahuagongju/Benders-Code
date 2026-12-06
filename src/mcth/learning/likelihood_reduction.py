"""Section 4.3.3 & Appendix Table 12: Offline-Trained Likelihood-Based Variable Reduction.

Implements the variable-likelihood logistic regression model and safe reduction rules:
  - Features g_{nt}^{x,eps} (Eq. eq:lr-metro-features):
      [x_nt^0, x_bar_nt^LP, y_bar_t^LP, rank(reduced_cost), local_demand_window,
       n*C, c_n^M, H, F, P, is_terminal]
  - Model      : PyTorch weighted logistic regression (AdamW, lr=0.003, wd=0.001, 400 epochs,
                 grad_clip=5.0, seed=20261016 — matching Appendix Table tab:learning_settings)
  - Training   : Trained OFFLINE on exact optimal solutions (x^{*,a}) of training instances,
                 then executed in ~1 ms at online solve time without retraining.
  - Reduction  : Fixes low-likelihood variables (L_{nt}^x < chi_x) to zero during Phase 1,
                 while ALWAYS retaining the highest-likelihood composition n_t^max at every
                 minute (Eq. eq:mandatory-options-revised), every variable active in x^0,
                 and every variable with positive root LP value.
  - Exactness  : Phase 2 restores all original variable bounds inside the SAME master model
                 while retaining every globally valid Benders & bus cut from Phase 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from mcth.data import Instance, SolveConfig, train_operating_cost
from mcth.learning.mlp_initializer import CandidateRankingMLP


def build_metro_variable_features(
    instance: Instance,
    config: SolveConfig,
    x0_rail: dict[int, int],
    x_lp: dict[tuple[int, int], float],
    reduced_costs: dict[tuple[int, int], float],
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Construct feature matrix for all metro composition variables x_{t, n}."""
    H = instance.horizon
    gap = instance.rail_minimum_gap
    cap = instance.rail_car_capacity
    summary = instance.demand_summary()
    total_arr = [
        summary["all_by_side"]["UP"][t] + summary["all_by_side"]["DOWN"][t] for t in range(H)
    ]
    max_win_demand = max(
        (sum(total_arr[max(0, t - gap) : min(H, t + gap + 1)]) for t in range(H)),
        default=1.0,
    )
    max_cost = train_operating_cost(config.max_cars, cap)

    y_lp = {t: sum(float(x_lp.get((t, n), 0.0)) for n in range(1, config.max_cars + 1)) for t in range(H)}

    keys = [(t, n) for t in range(H) for n in range(1, config.max_cars + 1)]
    rc_vals = np.array([reduced_costs.get(k, 0.0) for k in keys], dtype=np.float64)
    ranks = np.argsort(np.argsort(rc_vals)) / max(1.0, float(len(keys) - 1))

    rows = []
    for idx, (t, n) in enumerate(keys):
        in_x0 = 1.0 if x0_rail.get(t) == n else 0.0
        lp_v = float(x_lp.get((t, n), 0.0))
        rc_rank = float(ranks[idx])
        win_d = sum(total_arr[max(0, t - gap) : min(H, t + gap + 1)]) / max(1.0, max_win_demand)
        rows.append(
            [
                in_x0,
                lp_v,
                y_lp[t],
                rc_rank,
                win_d,
                (n * cap) / float(config.max_cars * cap),
                train_operating_cost(n, cap) / max_cost,
                gap / 6.0,
                instance.occupancy / 200.0,
                instance.rail_cycle / 120.0,
                1.0 if t == H - 1 else 0.0,
            ]
        )
    return keys, np.array(rows, dtype=np.float32)


class VariableLikelihoodModel:
    """Offline-trained weighted Logistic Regression estimating P(x_{nt}^* = 1 | g_{nt}^{x,eps})."""

    def __init__(
        self,
        lr: float = 0.003,
        weight_decay: float = 0.001,
        epochs: int = 400,
        grad_clip: float = 5.0,
        seed: int = 20261016,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.seed = seed

        self.linear: nn.Linear | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.final_loss: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> float:
        """Fit weighted binary cross-entropy logistic regression (Appendix Table 12)."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.feat_mean = X.mean(axis=0)
        self.feat_std = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        X_t = torch.from_numpy((X - self.feat_mean) / self.feat_std)
        y_t = torch.from_numpy(y.astype(np.float32))

        pos_count = max(1.0, float(y.sum()))
        neg_count = max(1.0, float(len(y) - pos_count))
        pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

        self.linear = nn.Linear(X.shape[1], 1)
        optimizer = torch.optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        final_loss = 0.0
        self.linear.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self.linear(X_t).squeeze(-1)
            loss = loss_fn(logits, y_t)
            loss.backward()
            nn.utils.clip_grad_norm_(self.linear.parameters(), self.grad_clip)
            optimizer.step()
            final_loss = float(loss.item())

        self.linear.eval()
        self.final_loss = final_loss
        return final_loss

    def predict_likelihoods(self, X: np.ndarray) -> np.ndarray:
        """Return predicted selection probabilities L_{nt}^x in (0, 1)."""
        assert self.linear is not None and self.feat_mean is not None and self.feat_std is not None
        X_t = torch.from_numpy((X - self.feat_mean) / self.feat_std)
        with torch.no_grad():
            return torch.sigmoid(self.linear(X_t).squeeze(-1)).numpy()

    def select_reduction_set(
        self,
        keys: list[tuple[int, int]],
        likelihoods: np.ndarray,
        threshold: float,
        x0_rail: dict[int, int],
        x_lp: dict[tuple[int, int], float],
    ) -> set[tuple[int, int]]:
        """Return reduction set R_x (Eq. eq:x-reduction-revised) while guaranteeing feasibility.

        Always preserves:
          - the highest-likelihood composition n_t^max at every minute t (Eq. eq:mandatory-options-revised);
          - every variable active in the initial feasible timetable x^0 or with positive LP value.
        """
        by_t: dict[int, list[tuple[int, float]]] = {}
        for (t, n), prob in zip(keys, likelihoods):
            by_t.setdefault(t, []).append((n, float(prob)))

        best_n_by_t = {t: max(items, key=lambda pair: pair[1])[0] for t, items in by_t.items()}

        reduction: set[tuple[int, int]] = set()
        for (t, n), prob in zip(keys, likelihoods):
            if n == best_n_by_t[t]:
                continue
            if x0_rail.get(t) == n:
                continue
            if x_lp.get((t, n), 0.0) > 1e-4:
                continue
            if float(prob) < threshold:
                reduction.add((t, n))
        return reduction

    def state_payload(self) -> dict[str, Any]:
        assert self.linear is not None and self.feat_mean is not None and self.feat_std is not None
        return {
            "in_dim": int(self.feat_mean.shape[0]),
            "state_dict": self.linear.state_dict(),
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "final_loss": self.final_loss,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "VariableLikelihoodModel":
        obj = cls()
        obj.linear = nn.Linear(int(payload["in_dim"]), 1)
        obj.linear.load_state_dict(payload["state_dict"])
        obj.linear.eval()
        obj.feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
        obj.feat_std = np.asarray(payload["feat_std"], dtype=np.float32)
        obj.final_loss = float(payload.get("final_loss", 0.0))
        return obj


@dataclass
class PretrainedLearningBundle:
    """Container holding offline-trained MLP (Module 1) and Logistic Regression (Module 2)."""

    mlp: CandidateRankingMLP
    lr_model: VariableLikelihoodModel
    trained_on: tuple[str, ...] = ()

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "mlp": self.mlp.state_payload(),
                "lr_model": self.lr_model.state_payload(),
                "trained_on": list(self.trained_on),
            },
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PretrainedLearningBundle":
        raw = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(
            mlp=CandidateRankingMLP.from_payload(raw["mlp"]),
            lr_model=VariableLikelihoodModel.from_payload(raw["lr_model"]),
            trained_on=tuple(raw.get("trained_on", ())),
        )
