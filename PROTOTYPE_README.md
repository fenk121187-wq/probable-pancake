# Prototype: Toy self-learning math/coding loop

This prototype demonstrates a minimal, fully local loop for Agent0:

- `synthesize_dataset.py` — creates `data/problems.jsonl` with small tasks (factorial, is_prime, fib, sum_list).
- `train_prototype.py` — loads those problems, generates trivial candidate implementations (stubs), runs tests, and stores passing solutions in `prototypes/successes/`.

Language model toy prototype
---------------------------

- `synthesize_corpus.py` — creates a small text corpus at `data/corpus.txt` for LM fine-tuning.
- `train_lm.py` — debug-friendly GPT-2 fine-tuning script using Hugging Face Trainer. Use `--dry_run` to only tokenize and validate the pipeline before training.

How to run the LM prototype (safe debug):

```bash
python -m src.agent0.prototype.synthesize_corpus
python -m src.agent0.prototype.train_lm --dry_run --corpus data/corpus.txt
```

To run a short training job (may be slow on CPU):

```bash
python -m src.agent0.prototype.train_lm --corpus data/corpus.txt --output_dir prototypes/gpt2_small --num_train_epochs 1
```

How to run (safe local demo):

```bash
python -m src.agent0.prototype.synthesize_dataset
python -m src.agent0.prototype.train_prototype
```

Notes & next steps:
- Replace heuristic `generate_candidate_stub` with a real model call (transformers `AutoModelForCausalLM`) to generate code.
- Replace `run_test` with an execution inside an isolated sandbox (Docker) for safety when running untrusted model outputs.
- Add GRPO/ADPO updates: use successful solutions to fine-tune the executor policy, and update the curriculum using reward signals.

This prototype is intentionally small so you can inspect outputs and verify the end-to-end loop locally before scaling.
