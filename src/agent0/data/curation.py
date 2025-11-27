"""Data curation utilities for Agent0"""
from typing import List, Tuple

from ..agents.executor_agent import ExecutorAgent
from ..metrics import self_consistency


def build_pool(curriculum, size: int = 100) -> List[str]:
    return curriculum.generate_tasks(size)


def compute_p_hat_for_pool(executor: ExecutorAgent, pool: List[str], k: int = 5) -> List[Tuple[str, float, str]]:
    """For each x in pool, sample k responses and compute (x, p_hat, y_tilde)."""
    results = []
    for x in pool:
        trajectories = executor.rollout(x, k)
        y_tilde, p_hat = executor.compute_pseudo_label(trajectories)
        results.append((x, p_hat, y_tilde))
    return results


def filter_dataset(pool_with_p, delta: float = 0.05):
    return [(x, p_hat, y_tilde) for (x, p_hat, y_tilde) in pool_with_p if abs(p_hat - 0.5) <= delta]
