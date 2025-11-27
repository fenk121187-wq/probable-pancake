"""Metrics and reward computation utilities for Agent0"""
from collections import Counter
from typing import List

def self_consistency(votes: List[str]):
    cnt = Counter(votes)
    y_tilde, count = cnt.most_common(1)[0]
    p_hat = count / max(1, len(votes))
    return y_tilde, p_hat


def r_unc(p_hat: float) -> float:
    """Uncertainty reward: 1 - 2 * |p_hat - 0.5|"""
    return 1.0 - 2.0 * abs(p_hat - 0.5)


def count_tool_calls(text: str, marker: str = "```output") -> int:
    return text.count(marker)


def repetition_penalty(tasks: List[str], lambda_rep: float = 0.5, tau_bleu: float = 0.8) -> List[float]:
    """Return a penalty per task proportional to its cluster size using a naive similarity metric.

    This is a placeholder that penalizes exact duplicates. Replace with BLEU-based clustering for production.
    """
    # naive duplicate-count penalty
    counts = Counter(tasks)
    B = len(tasks)
    penalties = [lambda_rep * counts[t] / max(1, B) for t in tasks]
    return penalties


def composite_reward(r_format: float, r_unc_val: float, r_tool: float, r_rep: float, lambda_unc=1.0, lambda_tool=1.0):
    val = max(0.0, (lambda_unc * r_unc_val + lambda_tool * r_tool) - r_rep)
    return r_format * val
