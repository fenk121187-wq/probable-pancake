"""Toy prototype training loop for Agent0.

This script demonstrates a minimal, safe-by-design loop:
- load problems from `data/problems.jsonl`
- for each problem: create a prompt and optionally call a text-generation model
- save the generated candidate as a `.py` file under `prototypes/candidates/`
- run the problem's tests against the candidate in a subprocess with timeout
- record pass/fail and save successful solutions

WARNING: executing generated code can be dangerous. This script runs code
locally using `subprocess` with a timeout. For any untrusted use, run within
an isolated sandbox (Docker container) and review code before executing.
"""
import json
import tempfile
import subprocess
import textwrap
from pathlib import Path
from typing import Dict
import logging

from src.agent0.rl.grpo import update_policy as grpo_update
from src.agent0.rl.adpo import update_policy as adpo_update
from src.agent0 import metrics


DATA_PATH = Path("data/problems.jsonl")
CANDIDATES_DIR = Path("prototypes/candidates")
SUCCESS_DIR = Path("prototypes/successes")


def load_problems(path: Path):
    problems = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            problems.append(json.loads(line))
    return problems


def generate_candidate_stub(prompt: str) -> str:
    """Return a very simple candidate solution as a string.

    In a real run this would call a language model (transformers) to generate code.
    Here we provide a naive, safe heuristic implementation for demonstration.
    """
    if "factorial" in prompt:
        return textwrap.dedent(
            """
            def factorial(n):
                if n <= 1:
                    return 1
                res = 1
                for i in range(2, n+1):
                    res *= i
                return res
            """
        )
    if "is_prime" in prompt:
        return textwrap.dedent(
            """
            def is_prime(n):
                if n < 2:
                    return False
                i = 2
                while i * i <= n:
                    if n % i == 0:
                        return False
                    i += 1
                return True
            """
        )
    if "fib" in prompt:
        return textwrap.dedent(
            """
            def fib(n):
                a, b = 0, 1
                for _ in range(n):
                    a, b = b, a + b
                return a
            """
        )
    if "sum_list" in prompt:
        return textwrap.dedent(
            """
            def sum_list(xs):
                s = 0
                for v in xs:
                    s += v
                return s
            """
        )
    # default: empty stub
    return "# no-op\n"


def run_test(candidate_code: str, test_code: str, timeout: int = 3) -> bool:
    """Run the combined code (candidate + test harness) and return True if tests pass."""
    # Create a temporary file that defines the functions, then imports them
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        sol_path = td_path / "solution.py"
        test_path = td_path / "runtest.py"

        sol_path.write_text(candidate_code, encoding="utf-8")

        # Build a small test harness that imports solution as a module and runs _check
        harness = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('solution', 'solution.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# user-provided test function must be named _check(mod)
def _run():
"""
        harness += "\n" + test_code + "\n" + "_check(mod)\n"
        test_path.write_text(harness, encoding="utf-8")

        try:
            proc = subprocess.run(["python", str(test_path)], capture_output=True, text=True, timeout=timeout)
            # consider exit code 0 as pass
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def main():
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    SUCCESS_DIR.mkdir(parents=True, exist_ok=True)

    problems = load_problems(DATA_PATH)
    results: Dict[str, bool] = {}

    for p in problems:
        pid = p["id"]
        prompt = p["prompt"].lower()
        test_code = p["test"]

        # generate (or load) candidate
        candidate = generate_candidate_stub(prompt)

        # write candidate file
        cand_file = CANDIDATES_DIR / f"{pid}.py"
        cand_file.write_text(candidate, encoding="utf-8")

        print(f"Testing candidate for {pid}...")
        passed = run_test(candidate, test_code)
        results[pid] = passed
        if passed:
            (SUCCESS_DIR / f"{pid}.py").write_text(candidate, encoding="utf-8")
            print(f"{pid}: PASS")
        else:
            print(f"{pid}: FAIL")

    print("Summary:")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")

    # --- Prototype RL integration (GRPO / ADPO stubs) ---
    logger = logging.getLogger("agent0.prototype.train_prototype")
    logger.info("Running prototype RL integration: collecting rewards and calling update stubs")

    # Prepare data for GRPO (curriculum) and ADPO (executor)
    tasks = [p["prompt"] for p in problems]
    rewards = [1.0 if results.get(p["id"], False) else 0.0 for p in problems]

    # Call GRPO update stub (Curriculum update)
    try:
        grpo_stats = grpo_update(model=None, tasks=tasks, rewards=rewards, log_probs=None)
        logger.info(f"GRPO update stats: {grpo_stats}")
    except Exception as e:
        logger.exception("GRPO update failed (stub)")

    # For ADPO, build simple trajectories and p_hats
    trajectories = []
    p_hats = []
    adpo_rewards = []
    for p in problems:
        pid = p["id"]
        passed = results.get(pid, False)
        # Create a single mock trajectory per problem for the prototype
        traj = {"transcript": ["candidate code"], "final_answer": "<impl>", "success": passed}
        trajectories.append([traj])
        p_hat = 1.0 if passed else 0.0
        p_hats.append(p_hat)
        adpo_rewards.append(1.0 if passed else 0.0)

    try:
        adpo_stats = adpo_update(model=None, trajectories=trajectories, rewards=adpo_rewards, p_hats=p_hats, log_probs=None)
        logger.info(f"ADPO update stats: {adpo_stats}")
    except Exception:
        logger.exception("ADPO update failed (stub)")


if __name__ == "__main__":
    main()
