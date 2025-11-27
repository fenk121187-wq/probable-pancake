"""GRPO (Grouped Relative Policy Optimization) algorithm for Curriculum Agent.

GRPO is a group-based PPO variant used to train the Curriculum Agent to maximize
the composite reward R_C. It groups trajectories by reward quartiles and applies
relative gradient updates to encourage high-reward task generation.

Reference: Algorithm 1 in the Agent0 paper.
"""
from typing import List, Optional, Dict, Any


def compute_advantages(
    rewards: List[float],
    baseline: Optional[float] = None,
    normalize: bool = True,
) -> List[float]:
    """Compute advantage estimates for GRPO update.
    
    Advantages are computed relative to a baseline (e.g., mean reward).
    If normalize=True, advantages are standardized to reduce variance.
    
    Args:
        rewards: List of trajectory rewards
        baseline: Baseline value for advantage (default: mean of rewards)
        normalize: Whether to normalize advantages
        
    Returns:
        List of advantage values
    """
    if baseline is None:
        baseline = sum(rewards) / max(1, len(rewards))
    
    advantages = [r - baseline for r in rewards]
    
    if normalize and len(advantages) > 1:
        mean_adv = sum(advantages) / len(advantages)
        variance = sum((a - mean_adv) ** 2 for a in advantages) / len(advantages)
        std = (variance ** 0.5) + 1e-8
        advantages = [(a - mean_adv) / std for a in advantages]
    
    return advantages


def group_by_reward_quartile(rewards: List[float]) -> Dict[int, List[int]]:
    """Group trajectory indices by reward quartile.
    
    GRPO groups trajectories into quartiles and applies stronger gradient
    updates to top-quartile (high reward) trajectories.
    
    Args:
        rewards: List of trajectory rewards
        
    Returns:
        Dict mapping quartile (0-3) to list of trajectory indices
    """
    if not rewards:
        return {}
    
    # Sort rewards with original indices
    sorted_indices = sorted(range(len(rewards)), key=lambda i: rewards[i])
    quartile_size = max(1, len(rewards) // 4)
    
    groups = {}
    for q in range(4):
        start_idx = q * quartile_size
        end_idx = (q + 1) * quartile_size if q < 3 else len(sorted_indices)
        groups[q] = sorted_indices[start_idx:end_idx]
    
    return groups


def compute_policy_gradient(
    log_probs: List[float],
    advantages: List[float],
    quartile_groups: Dict[int, List[int]],
) -> float:
    """Compute policy gradient with GRPO weighting.
    
    GRPO applies stronger weight to high-reward (top quartile) trajectories.
    Gradient = sum over all trajectories of:
        weight_q * advantage_i * log_prob_i
    where weight_q increases with quartile rank.
    
    Args:
        log_probs: List of log probabilities for generated tasks
        advantages: List of advantage estimates
        quartile_groups: Dict mapping quartile to trajectory indices
        
    Returns:
        Scalar policy gradient loss (negated for gradient ascent)
    """
    if not log_probs or not advantages:
        return 0.0
    
    # Weight by quartile: Q0=1.0, Q1=1.5, Q2=2.0, Q3=3.0
    quartile_weights = {0: 1.0, 1: 1.5, 2: 2.0, 3: 3.0}
    
    total_loss = 0.0
    for quartile, indices in quartile_groups.items():
        weight = quartile_weights.get(quartile, 1.0)
        for idx in indices:
            if idx < len(log_probs) and idx < len(advantages):
                total_loss += weight * advantages[idx] * log_probs[idx]
    
    return -total_loss / max(1, len(log_probs))  # Negative for gradient ascent


def update_policy(
    model: Optional[Any] = None,
    tasks: Optional[List[str]] = None,
    rewards: Optional[List[float]] = None,
    log_probs: Optional[List[float]] = None,
    lr: float = 1e-5,
    clip_eps: float = 0.2,
    num_gradient_steps: int = 1,
) -> Dict[str, Any]:
    """Perform GRPO update step for the Curriculum Agent policy.
    
    This function:
    1. Computes advantage estimates from rewards
    2. Groups trajectories by reward quartile
    3. Computes policy gradient with GRPO weighting
    4. Applies PPO-style clipping (optional)
    5. Updates model weights via backpropagation
    
    Args:
        model: Language model to update
        tasks: List of generated task prompts
        rewards: List of composite rewards (R_C values)
        log_probs: Pre-computed log probabilities of task generation
                   (if None, would be computed from model and tasks)
        lr: Learning rate for gradient updates
        clip_eps: PPO clipping epsilon (prevents large updates)
        num_gradient_steps: Number of update iterations
        
    Returns:
        Dict with training statistics (loss, max_grad, etc.)
    """
    stats = {
        "loss": 0.0,
        "max_advantage": 0.0,
        "mean_reward": 0.0,
        "quartile_counts": {},
    }
    
    if not rewards or model is None:
        return stats
    
    # Step 1: Compute advantages
    advantages = compute_advantages(rewards, normalize=True)
    stats["max_advantage"] = max(advantages) if advantages else 0.0
    stats["mean_reward"] = sum(rewards) / len(rewards)
    
    # Step 2: Group by quartile
    quartile_groups = group_by_reward_quartile(rewards)
    stats["quartile_counts"] = {q: len(indices) for q, indices in quartile_groups.items()}
    
    # Step 3: Compute policy gradient
    if log_probs is None:
        # TODO: compute log_probs from model.forward(tasks)
        log_probs = [0.0] * len(tasks)
    
    for step in range(num_gradient_steps):
        loss = compute_policy_gradient(log_probs, advantages, quartile_groups)
        stats["loss"] = loss
        
        # Step 4-5: Gradient update
        # TODO: call optimizer.zero_grad(), loss.backward(), optimizer.step()
        # For now, just a placeholder
    
    return stats
