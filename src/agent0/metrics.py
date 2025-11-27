"""Metrics and reward computation for Agent0 framework.

Implements the reward computation for the Curriculum Agent (R_C) as defined in the paper.
R_C = λ_unc * R_unc + λ_tool * R_tool - R_rep

where:
- R_unc: uncertainty reward (penalizes easily solvable tasks)
- R_tool: tool-use reward (encourages tasks requiring code interpreter)
- R_rep: repetition penalty (discourages duplicate/similar tasks)
"""
from collections import Counter
from typing import List, Dict


def self_consistency(votes: List[str]) -> tuple:
    """Compute pseudo-label y_tilde and success probability p_hat via majority voting.
    
    Args:
        votes: List of final answers from executor rollouts
        
    Returns:
        (y_tilde, p_hat): majority answer and confidence score
    """
    cnt = Counter(votes)
    if not cnt:
        return "", 0.0
    y_tilde, count = cnt.most_common(1)[0]
    p_hat = count / max(1, len(votes))
    return y_tilde, p_hat


def r_unc(p_hat: float) -> float:
    """Uncertainty reward: R_unc = 1 - 2 * |p_hat - 0.5|
    
    Rewards tasks where executor success is uncertain (p_hat ≈ 0.5).
    Maximum reward at p_hat=0.5 (uncertain), minimum at p_hat=0 or p_hat=1 (certain).
    
    Args:
        p_hat: Executor success probability [0, 1]
        
    Returns:
        Uncertainty reward in range [0, 1]
    """
    return max(0.0, 1.0 - 2.0 * abs(p_hat - 0.5))


def r_tool(trajectories: List[Dict], tool_marker: str = "<tool>") -> float:
    """Tool-use reward: encourages tasks requiring code interpreter.
    
    Computes fraction of trajectories that use the provided tool.
    
    Args:
        trajectories: List of executor trajectory dicts with 'transcript' key
        tool_marker: String marker indicating tool usage in transcript
        
    Returns:
        Tool-use reward in range [0, 1]
    """
    if not trajectories:
        return 0.0
    
    uses_tool = 0
    for traj in trajectories:
        transcript = traj.get("transcript", "")
        if isinstance(transcript, list):
            transcript = " ".join(transcript)
        if tool_marker in transcript:
            uses_tool += 1
    
    return uses_tool / len(trajectories)


def r_rep(tasks: List[str], lambda_rep: float = 0.5, method: str = "exact") -> List[float]:
    """Repetition penalty: discourage similar/duplicate tasks.
    
    Current implementation uses exact matching. For production, replace with
    BLEU-based clustering or semantic similarity (e.g., embeddings).
    
    Args:
        tasks: List of generated task prompts
        lambda_rep: Penalty scaling factor
        method: 'exact' (duplicates) or 'bleu' (future: semantic similarity)
        
    Returns:
        Per-task repetition penalties
    """
    if method == "exact":
        counts = Counter(tasks)
        B = max(1, len(tasks))
        penalties = [lambda_rep * counts[t] / B for t in tasks]
        return penalties
    else:
        # TODO: implement BLEU-based or embedding-based clustering
        return [0.0] * len(tasks)


def composite_reward_c(
    r_unc_val: float,
    r_tool_val: float,
    r_rep_val: float,
    r_format: float = 1.0,
    lambda_unc: float = 1.0,
    lambda_tool: float = 1.0,
) -> float:
    """Compute composite reward R_C for Curriculum Agent.
    
    R_C = r_format * (λ_unc * R_unc + λ_tool * R_tool - R_rep)
    
    Args:
        r_unc_val: Uncertainty reward component
        r_tool_val: Tool-use reward component
        r_rep_val: Repetition penalty (subtracted)
        r_format: Format/validity reward (binary: 1.0 if valid, 0.0 if invalid)
        lambda_unc: Weight for uncertainty component
        lambda_tool: Weight for tool-use component
        
    Returns:
        Composite reward for task
    """
    return r_format * max(0.0, lambda_unc * r_unc_val + lambda_tool * r_tool_val - r_rep_val)
