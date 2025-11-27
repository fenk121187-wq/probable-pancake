"""Curriculum Agent for Agent0 self-evolutionary framework.

The Curriculum Agent (πθ) generates frontier tasks that are appropriately challenging 
for the current Executor Agent. It is trained using GRPO to maximize the composite 
reward signal R_C, which balances task difficulty, tool requirement, and diversity.

See Algorithm 1 in the paper for the full training loop.
"""
from typing import List, Dict, Tuple, Any
from src.agent0 import metrics


class CurriculumAgent:
    """Curriculum Agent that generates and rewards tasks.

    The curriculum agent uses a language model (πθ) to generate task prompts.
    Each task's reward is computed based on:
    - R_unc: uncertainty (does executor struggle with this task?)
    - R_tool: tool usage (does task require code interpreter?)
    - R_rep: diversity penalty (is this task redundant?)

    Attributes:
        model: Base language model for task generation
        tokenizer: Tokenizer for the model
        config: Configuration dict with hyperparameters
    """

    def __init__(self, model=None, tokenizer=None, config=None):
        """Initialize Curriculum Agent.
        
        Args:
            model: Pretrained language model (e.g., from transformers)
            tokenizer: Corresponding tokenizer
            config: Dict with keys like 'batch_size', 'lambda_unc', 'lambda_tool', etc.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or {}
        self.generation_history = []  # Track all generated tasks for diversity

    def generate_tasks(self, batch_size: int) -> List[str]:
        """Generate batch_size task prompts using the model.
        
        In a real implementation, this would call the language model with
        appropriate prompting to generate diverse, novel tasks.
        
        Args:
            batch_size: Number of tasks to generate
            
        Returns:
            List of task prompt strings
        """
        # TODO: call self.model.generate() with task-generation prompts
        # For now, return stub tasks
        return [f"Task {i}: Implement a solution that requires reasoning" for i in range(batch_size)]

    def compute_reward_c(
        self,
        tasks: List[str],
        executor: Any,
        samples_k: int = 5,
    ) -> Tuple[List[float], List[Dict]]:
        """Compute composite reward R_C for each task using executor feedback.
        
        For each task x in tasks:
        1. Sample k responses from executor
        2. Compute pseudo-label y_tilde and success probability p_hat
        3. Compute R_unc = 1 - 2|p_hat - 0.5|  (uncertainty reward)
        4. Compute R_tool (fraction of trajectories using tool)
        5. Compute R_rep (repetition penalty based on task similarity)
        6. Combine: R_C = λ_unc * R_unc + λ_tool * R_tool - R_rep
        
        Args:
            tasks: List of task prompts to evaluate
            executor: ExecutorAgent instance for rollout
            samples_k: Number of executor samples per task
            
        Returns:
            (rewards, trajectories_list): List of R_C values and all trajectories
        """
        rewards = []
        all_trajectories = []
        
        lambda_unc = self.config.get("lambda_unc", 1.0)
        lambda_tool = self.config.get("lambda_tool", 1.0)
        r_format_val = self.config.get("r_format", 1.0)  # 1.0 if task format valid, 0.0 if invalid
        
        for task in tasks:
            # Step 1: Sample k trajectories from executor
            trajectories = executor.rollout(task, k=samples_k)
            all_trajectories.append(trajectories)
            
            # Step 2: Extract answers and compute p_hat
            answers = [t.get("final_answer") for t in trajectories]
            y_tilde, p_hat = metrics.self_consistency(answers)
            
            # Step 3: Compute R_unc
            r_unc_val = metrics.r_unc(p_hat)
            
            # Step 4: Compute R_tool
            r_tool_val = metrics.r_tool(trajectories)
            
            # Step 5: R_rep is computed batch-wise below
            # For now, placeholder
            r_rep_val = 0.0
            
            # Step 6: Combine into R_C
            r_c = metrics.composite_reward_c(
                r_unc_val=r_unc_val,
                r_tool_val=r_tool_val,
                r_rep_val=r_rep_val,
                r_format=r_format_val,
                lambda_unc=lambda_unc,
                lambda_tool=lambda_tool,
            )
            rewards.append(r_c)
            
            # Track for diversity
            self.generation_history.append(task)
        
        # Compute repetition penalties across batch
        rep_penalties = metrics.r_rep(tasks, lambda_rep=self.config.get("lambda_rep", 0.5))
        
        # Adjust rewards by repetition penalty
        final_rewards = [r - rep_pen for r, rep_pen in zip(rewards, rep_penalties)]
        
        return final_rewards, all_trajectories

    def train_grpo(
        self,
        tasks: List[str],
        rewards: List[float],
        learning_rate: float = 1e-5,
        clip_eps: float = 0.2,
    ):
        """Train curriculum policy using GRPO algorithm.
        
        This stub calls the GRPO optimizer to update the model weights.
        The actual gradient computation should use the policy model to
        compute log probabilities of generating each task.
        
        Args:
            tasks: List of task prompts that were generated
            rewards: Corresponding reward signals for each task
            learning_rate: GRPO learning rate
            clip_eps: PPO-style clipping epsilon
        """
        # TODO: integrate with rl.grpo.update_policy
        # from src.agent0.rl.grpo import update_policy
        # update_policy(self.model, tasks, rewards, lr=learning_rate, clip_eps=clip_eps)
        pass
