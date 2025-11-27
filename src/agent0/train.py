"""Top-level training orchestration for the Agent0 scaffold.

This is a debug-friendly CLI that demonstrates the intended control flow. It does not perform
real training; it runs a skeleton loop using the stubs in `agents/`, `rl/`, and `data/`.
"""
import argparse
import yaml
from agents.curriculum_agent import CurriculumAgent
from agents.executor_agent import ExecutorAgent


def main(config_path: str, mode: str = "debug"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    curriculum = CurriculumAgent(config=cfg)
    executor = ExecutorAgent(config=cfg)

    if mode == "debug":
        print("Running debug skeleton for Agent0")
        X = curriculum.generate_tasks(4)
        for x in X:
            trajectories = executor.rollout(x, cfg.get("samples_k", 5))
            y_tilde, p_hat = executor.compute_pseudo_label(trajectories)
            print(f"task={x[:40]!r}, y_tilde={y_tilde}, p_hat={p_hat:.2f}")
    else:
        print("Full training mode not implemented in scaffold.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["debug", "train"], default="debug")
    args = parser.parse_args()
    main(args.config, args.mode)
