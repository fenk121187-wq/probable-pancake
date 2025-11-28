"""Agent0 RL module initialization."""
from src.agent0.rl.grpo import update_policy as grpo_update
from src.agent0.rl.adpo import update_policy as adpo_update

__all__ = ["grpo_update", "adpo_update"]
