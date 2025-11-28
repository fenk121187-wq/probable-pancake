"""Generate a tiny text corpus for toy LM training.

This script writes `data/corpus.txt` with short lines suitable for a quick demo
fine-tune of a small causal LM (GPT-2). The corpus is intentionally tiny so the
training script can run in debug/dry-run mode on CPU.

Usage:
    python -m src.agent0.prototype.synthesize_corpus
"""
from pathlib import Path

SAMPLE_LINES = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning enables systems to improve from data.",
    "Reinforcement learning can teach agents to plan and act.",
    "Curriculum learning gradually increases task difficulty.",
    "Self-consistency aggregates multiple model outputs.",
    "Tool use helps agents compute and verify results.",
    "Autonomous agents generate and solve problems iteratively.",
    "Small examples are useful for debugging training code.",
    "Python is a popular language for ML research.",
    "Testing and CI ensure code quality and reproducibility.",
]

OUT_PATH = Path("data/corpus.txt")


def write_corpus(lines: int = 100, out_path: Path = OUT_PATH) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(lines):
            # cycle through SAMPLE_LINES for variety
            f.write(SAMPLE_LINES[i % len(SAMPLE_LINES)] + "\n")
    return out_path


if __name__ == "__main__":
    path = write_corpus(lines=200)
    print(f"Wrote toy corpus to {path}")
