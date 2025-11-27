# agent0

Agent0 — a scaffold for the self-evolutionary framework (Curriculum Agent πθ and Executor Agent πϕ).

This repository provides a documented scaffold with code stubs, configs, tests, and CI to reproduce the Agent0 research project. It is intended as a starting point for experimental implementations that use Python, PyTorch and Hugging Face Transformers.

Quickstart

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run a debug skeleton run:

```bash
python src/agent0/train.py --config configs/default.yaml --mode debug
```

Repository layout

- `configs/` — default hyperparameters and experiment configs
- `src/agent0/` — package with agents, RL modules, tools, data and training
- `docs/` — architecture and algorithm notes
- `tests/` — unit tests (metrics and small utilities)
- `.github/workflows/ci.yml` — CI to run tests

License

This scaffold uses the MIT license by default. See `LICENSE`.

If you'd like a runnable prototype (toy GPT-2 experiment) or a GitHub repo push, tell me and I will proceed.
