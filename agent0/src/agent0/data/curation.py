"""Data curation utilities for building D(t).

Stubs for pool generation and filtering based on p_hat.
"""
from typing import List, Tuple


def build_pool(generator, size: int = 32) -> List[str]:
    return generator.generate_tasks(batch_size=size)


def compute_p_hat_for_pool(executor, pool: List[str], k: int = 3) -> List[Tuple[str, float, str]]:
    results = []
    for x in pool:
        ys = executor.sample_responses(x, k=k)
        y_tilde = max(set(ys), key=ys.count)
        p_hat = ys.count(y_tilde) / len(ys)
        results.append((x, p_hat, y_tilde))
    return results


def filter_dataset(pool_with_p_hat, delta: float = 0.05):
    return [entry for entry in pool_with_p_hat if abs(entry[1] - 0.5) <= delta]
