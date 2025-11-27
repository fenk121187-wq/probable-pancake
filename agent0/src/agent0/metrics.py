"""Metric utilities: self-consistency, tool counts, repetition penalty."""
from collections import Counter
from typing import List


def self_consistency(votes: List[str]):
    cnt = Counter(votes)
    y_tilde, count = cnt.most_common(1)[0]
    p_hat = count / len(votes)
    return y_tilde, p_hat


def r_unc(p_hat: float) -> float:
    return 1.0 - 2.0 * abs(p_hat - 0.5)


def count_tool_calls(y: str, marker: str = "```output") -> int:
    return y.count(marker)


def repetition_penalty(xs: List[str], lambda_rep: float = 0.1):
    # Very small placeholder: count duplicates normalized by batch size
    n = len(xs)
    cnt = Counter(xs)
    penalty = 0.0
    for x, c in cnt.items():
        if c > 1:
            penalty += (c - 1) / n
    return lambda_rep * penalty
