"""Minimal CLI entrypoint for Agent0 scaffold.

This module provides a debug-mode run that demonstrates interactions between stubs.
"""
import argparse
import yaml
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", default="run")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    print("Loaded config:", cfg)

    if args.mode == "debug":
        print("Starting debug run (stubs)")
        from .agents.curriculum_agent import CurriculumAgent
        from .agents.executor_agent import ExecutorAgent

        cur = CurriculumAgent()
        exe = ExecutorAgent()

        tasks = cur.generate_tasks(batch_size=2)
        print("Generated tasks:", tasks)

        # sample executor outputs (stub)
        for x in tasks:
            ys = exe.sample_responses(x, k=cfg.get("samples_k", 3))
            print("Responses for task:", ys)


if __name__ == "__main__":
    main()
