"""Curriculum agent skeleton for Agent0"""
from typing import List, Any


class CurriculumAgent:
    """Skeleton Curriculum Agent.

    Responsibilities:
    - load a base LLM or a policy wrapper
    - generate candidate tasks
    - compute composite reward R_C for each task
    - expose a train_grpo() stub to update the policy
    """

    def __init__(self, model=None, tokenizer=None, config=None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or {}

    def generate_tasks(self, batch_size: int) -> List[str]:
        """Return a list of textual tasks/prompts."""
        return ["Solve: compute fib(n) with constraints" for _ in range(batch_size)]

    def compute_reward_rc(self, x: str, executor) -> float:
        """Compute composite reward R_C for task x using executor instance.

        This is a stub that should call functions in `metrics` to compute
        R_unc, R_tool, R_rep and return R_C according to Eq. (5).
        """
        # TODO: implement by using `executor` to sample k responses and call metrics
        return 0.0

    def train_grpo(self, X: List[str], rewards: List[float]):
        """Placeholder: GRPO update step for curriculum policy."""
        # TODO: call rl.grpo.update_policy
        pass
