"""Synthesize a small dataset of math/coding problems with unit-test checks.

This script generates a JSONL file `data/problems.jsonl` containing simple
function-writing problems suitable for a toy curriculum. Each entry contains:
- id: unique id
- prompt: textual task prompt for the model
- test: python code (string) that imports the user's solution and asserts correctness

These problems are intentionally small (factorial, is_prime, fib) to make
local sandboxing tractable for demos.
"""
import json
from pathlib import Path


def make_problems():
    problems = []

    problems.append({
        "id": "factorial",
        "prompt": "Implement a function `def factorial(n):` that returns n! (n >= 0).",
        "test": """
def _check(solution_module):
    assert solution_module.factorial(0) == 1
    assert solution_module.factorial(1) == 1
    assert solution_module.factorial(5) == 120
""",
    })

    problems.append({
        "id": "is_prime",
        "prompt": "Implement `def is_prime(n):` that returns True if n is prime, else False.",
        "test": """
def _check(solution_module):
    assert solution_module.is_prime(2) is True
    assert solution_module.is_prime(15) is False
    assert solution_module.is_prime(97) is True
""",
    })

    problems.append({
        "id": "fib",
        "prompt": "Implement `def fib(n):` that returns the nth Fibonacci number (fib(0)=0, fib(1)=1).",
        "test": """
def _check(solution_module):
    assert solution_module.fib(0) == 0
    assert solution_module.fib(1) == 1
    assert solution_module.fib(7) == 13
""",
    })

    problems.append({
        "id": "sum_list",
        "prompt": "Implement `def sum_list(xs):` that returns the sum of a list of numbers.",
        "test": """
def _check(solution_module):
    assert solution_module.sum_list([1,2,3]) == 6
    assert solution_module.sum_list([]) == 0
""",
    })

    return problems


def write_problems(out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    problems = make_problems()
    with out_path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    write_problems(Path("data/problems.jsonl"))
    print("Wrote data/problems.jsonl with example problems")
