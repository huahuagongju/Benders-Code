"""Learning-based acceleration modules (Sections 4.3.2 & 4.3.3, Appendix Table 12)."""

from mcth.learning.candidates import CandidateEvaluation, evaluate_candidate_fast, generate_candidate_grid
from mcth.learning.likelihood_reduction import VariableLikelihoodModel, build_metro_variable_features
from mcth.learning.mlp_initializer import CandidateRankingMLP, train_and_select_initial_solution

__all__ = [
    "CandidateEvaluation",
    "CandidateRankingMLP",
    "VariableLikelihoodModel",
    "build_metro_variable_features",
    "evaluate_candidate_fast",
    "generate_candidate_grid",
    "train_and_select_initial_solution",
]
