"""Top-level training orchestration for the Agent0 scaffold.

This is a debug-friendly CLI that demonstrates the intended control flow. It does not perform
real training; it runs a skeleton loop using the stubs in `agents/`, `rl/`, and `data/`.
"""
import argparse
import logging
from pathlib import Path

import yaml

from src.agent0.agents.curriculum_agent import CurriculumAgent
from src.agent0.agents.executor_agent import ExecutorAgent
from src.agent0.utils import get_logger

logger = get_logger(__name__)


def main(config_path: str, mode: str = "debug") -> None:
    """Main training loop orchestration.
    
    Args:
        config_path: Path to YAML configuration file
        mode: Training mode ('debug' or 'train')
        
    Raises:
        FileNotFoundError: If config file not found
        Exception: On training errors
    """
    try:
        # Load configuration
        config_file = Path(config_path)
        if not config_file.exists():
            logger.error(f"Config file not found: {config_path}")
            raise FileNotFoundError(f"Config not found: {config_path}")
        
        with open(config_file) as f:
            cfg = yaml.safe_load(f)
        
        logger.info(f"Loaded config from {config_path}")
        logger.debug(f"Config: {cfg}")
        
        # Initialize agents
        curriculum = CurriculumAgent(config=cfg)
        executor = ExecutorAgent(config=cfg)
        logger.info("Initialized Curriculum and Executor agents")
        
        if mode == "debug":
            logger.info("Running debug skeleton for Agent0")
            
            # Generate tasks from curriculum
            batch_size = cfg.get("batch_size", 4)
            X = curriculum.generate_tasks(batch_size)
            logger.info(f"Generated {len(X)} tasks")
            
            # Evaluate each task with executor
            for i, x in enumerate(X):
                samples_k = cfg.get("samples_k", 5)
                trajectories = executor.rollout(x, k=samples_k)
                y_tilde, p_hat = executor.compute_pseudo_label(trajectories)
                logger.info(f"Task {i}: p_hat={p_hat:.3f}, answer={y_tilde!r}")
        
        elif mode == "train":
            logger.warning("Full training mode not implemented in scaffold.")
        else:
            logger.error(f"Unknown mode: {mode}")
    
    except Exception as e:
        logger.error(f"Error in main: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Agent0 training scaffold",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["debug", "train"],
        default="debug",
        help="Training mode",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    
    args = parser.parse_args()
    
    # Set logging level
    logging.getLogger("src.agent0").setLevel(args.log_level)
    
    main(args.config, args.mode)
