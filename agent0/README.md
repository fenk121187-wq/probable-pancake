Agent0 — Self‑Evolutionary Framework
==================================

Agent0 is a research scaffold for the self‑evolutionary dual-agent framework (Curriculum Agent πθ and Executor Agent πϕ).

This repository provides a documented scaffold with code stubs, configs, tests, and CI to help reproduce and extend the method.

Quickstart
---------

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the minimal debug entrypoint:

```bash
python -m src.agent0.train --config configs/default.yaml --mode debug
```

Repository layout
---------------

- `configs/` — YAML configs
- `src/agent0/` — package sources (agents, rl, tools, data)
- `docs/` — architecture and algorithm description
- `tests/` — unit tests
- `.github/workflows/ci.yml` — CI

License: MIT (see `LICENSE`)

If you want a runnable prototype (toy GPT-2 experiment) say "prototype" and I will add the experiment harness.
