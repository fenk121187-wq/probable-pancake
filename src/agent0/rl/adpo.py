"""ADPO (Advantage-weighted Distributional Policy Optimization) for Executor Agent.

ADPO trains the Executor Agent to solve increasingly complex tasks by learning from
successful trajectories. It uses advantage-weighted policy updates that scale based
on task difficulty (estimated by p_hat, the executor's success probability).

Reference: Algorithm 1 in the Agent0 paper.
"""
from typing import List, Optional, Dict, Any
import math


def confidence_scaling(
    p_hat: float,
    kind: str = "linear",
    sigmoid_temp: float = 12.0,
) -> float:
    """Compute confidence scaling factor based on executor success probability.
    
    The scaling function f(p_hat) determines how much to weight the policy update:
    - Linear: f(p_hat) = p_hat (weights success probability directly)
    - Sigmoid: f(p_hat) = 1 / (1 + exp(-T * (p_hat - 0.5))) (smooth sigmoid around 0.5)
    - Threshold: f(p_hat) = 1 if p_hat > τ else 0 (binary)
    
    Args:
        p_hat: Executor success probability [0, 1]
        kind: Scaling function type ('linear', 'sigmoid', 'threshold')
        sigmoid_temp: Temperature for sigmoid function (controls sharpness)
        
    Returns:
        Scaling factor in range [0, 1]
    """
    if kind == "linear":
        return p_hat
    elif kind == "sigmoid":
        return 1.0 / (1.0 + math.exp(-sigmoid_temp * (p_hat - 0.5)))
    elif kind == "threshold":
        threshold = 0.5
        return 1.0 if p_hat > threshold else 0.0
    else:
        return p_hat


def compute_scaled_advantages(
    advantages: List[float],
    p_hats: List[float],
    scaling_kind: str = "linear",
) -> List[float]:
    """Compute advantage-weighted updates scaled by confidence.
    
    Scaling allows the policy to place more weight on trajectories where the
    executor is uncertain (moderate p_hat) vs. very confident (p_hat near 1).
    
    Args:
        advantages: List of advantage estimates
        p_hats: List of executor success probabilities for each trajectory
        scaling_kind: Confidence scaling function type
        
    Returns:
        List of scaled advantage values
    """
    if len(advantages) != len(p_hats):
        return advantages
    
    scaled = []
    for adv, p_hat in zip(advantages, p_hats):
        scale = confidence_scaling(p_hat, kind=scaling_kind)
        scaled.append(adv * scale)
    
    return scaled


def compute_policy_loss(
    log_probs: List[float],
    scaled_advantages: List[float],
    entropy_coeff: float = 0.01,
) -> float:
    """Compute policy loss for ADPO update.
    
    Loss = -mean(log_prob * scaled_advantage) + entropy_coeff * entropy
    
    The entropy term encourages exploration.
    
    Args:
        log_probs: Log probabilities of taken actions
        scaled_advantages: Advantage-weighted by confidence
        entropy_coeff: Coefficient for entropy regularization
        
    Returns:
        Scalar loss value (to be minimized)
    """
    if not log_probs or not scaled_advantages:
        return 0.0
    
    policy_loss = -sum(lp * sa for lp, sa in zip(log_probs, scaled_advantages))
    policy_loss /= len(log_probs)
    
    # TODO: add entropy term for exploration
    # entropy = -sum(p * log(p)) would go here
    
    return policy_loss


def update_policy(
    model: Optional[Any] = None,
    trajectories: Optional[List[Dict]] = None,
    rewards: Optional[List[float]] = None,
    p_hats: Optional[List[float]] = None,
    log_probs: Optional[List[float]] = None,
    lr: float = 1e-5,
    num_epochs: int = 1,
    scaling_kind: str = "linear",
    entropy_coeff: float = 0.01,
) -> Dict[str, Any]:
    """Perform ADPO update step for the Executor Agent policy.
    
    This function:
    1. Computes advantage estimates from rewards
    2. Scales advantages by executor confidence (p_hat)
    3. Computes policy loss with entropy regularization
    4. Updates model weights via backpropagation
    
    Args:
        model: Language model to update
        trajectories: List of executor trajectory dicts
        rewards: List of trajectory rewards
        p_hats: List of executor success probabilities for each trajectory
        log_probs: Pre-computed log probabilities of actions
                   (if None, would be computed from model)
        lr: Learning rate for gradient updates
        num_epochs: Number of update epochs
        scaling_kind: Confidence scaling function type
        entropy_coeff: Weight for entropy regularization
        
    Returns:
        Dict with training statistics (loss, mean_p_hat, etc.)
    """
    stats = {
        "loss": 0.0,
        "mean_p_hat": 0.0,
        "mean_advantage": 0.0,
        "mean_scaled_advantage": 0.0,
    }
    
    if not rewards or not p_hats or model is None:
        return stats
    
    # Step 1: Compute advantages
    baseline = sum(rewards) / len(rewards)
    advantages = [r - baseline for r in rewards]
    stats["mean_advantage"] = baseline
    stats["mean_p_hat"] = sum(p_hats) / len(p_hats)
    
    # Step 2: Scale by confidence
    scaled_advantages = compute_scaled_advantages(
        advantages,
        p_hats,
        scaling_kind=scaling_kind,
    )
    stats["mean_scaled_advantage"] = (
        sum(scaled_advantages) / len(scaled_advantages) if scaled_advantages else 0.0
    )
    
    # Step 3-4: Compute loss and update
    if log_probs is None:
        # TODO: compute log_probs from model.forward(trajectories)
        log_probs = [0.0] * len(trajectories)
    
    for epoch in range(num_epochs):
        loss = compute_policy_loss(log_probs, scaled_advantages, entropy_coeff)
        stats["loss"] = loss
        
        # Update weights:
        # TODO: call optimizer.zero_grad(), loss.backward(), optimizer.step()
        # For now, just a placeholder
    
    return stats
