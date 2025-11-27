# Prototype: Toy self-learning math/coding loop

This prototype demonstrates a minimal, fully local loop for Agent0:

- `synthesize_dataset.py` — creates `data/problems.jsonl` with small tasks (factorial, is_prime, fib, sum_list).
- `train_prototype.py` — loads those problems, generates trivial candidate implementations (stubs), runs tests, and stores passing solutions in `prototypes/successes/`.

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
