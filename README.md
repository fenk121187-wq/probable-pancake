# Agent0

Agent0 — a scaffold for the self-evolutionary framework (Curriculum Agent πθ and Executor Agent πϕ).

This repository provides a documented, well-structured scaffold with code stubs, configs, tests, and CI/CD for reproducing and extending the Agent0 research project. It is intended as a starting point for experimental implementations using Python, PyTorch, and Hugging Face Transformers.

## Features

- 🤖 Modular architecture for dual-agent framework (Curriculum & Executor)
- 📦 Production-ready project structure with proper packaging
- 🧪 Comprehensive testing setup with pytest
- 🔄 GitHub Actions CI/CD pipeline
- 📚 Well-documented code with type hints
- 🛠️ Development tools (black, isort, flake8, mypy)

## Installation

### Quick Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd agent0
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### For Development

Install with development dependencies:
```bash
pip install -r requirements.txt
# Or using pip extras:
pip install -e ".[dev]"
```

## Quick Start

### Run a debug skeleton run:

```bash
python -m src.agent0.train --config configs/default.yaml --mode debug
```

### Run tests:

```bash
make test
```

### Prototype demo (toy GPT-2 experiment):

```bash
python -m src.agent0.prototype.synthesize_dataset
python -m src.agent0.prototype.train_prototype
```

LM prototype (toy fine-tune)
----------------------------

Generate a small corpus and run a dry-run tokenization to validate the pipeline:

```bash
python -m src.agent0.prototype.synthesize_corpus
python -m src.agent0.prototype.train_lm --dry_run --corpus data/corpus.txt
```

Run a short training job (recommended only on GPU or with small epochs on CPU):

```bash
python -m src.agent0.prototype.train_lm --corpus data/corpus.txt --output_dir prototypes/gpt2_small --num_train_epochs 1
```

## Available Make Commands

```bash
make install      # Install dependencies
make test         # Run unit tests
make run-local    # Run debug training
```

## Repository Layout

```
agent0/
├── configs/           # YAML configuration files for experiments
├── src/agent0/        # Main package source code
│   ├── agents/        # Curriculum and Executor agent implementations
│   ├── rl/           # Reinforcement learning modules (ADPO, GRPO)
│   ├── tools/        # Code interpreter and utilities
│   ├── data/         # Data curation and loading
│   ├── prototype/    # Prototype implementations (toy GPT-2)
│   ├── train.py      # Main training entrypoint
│   ├── metrics.py    # Evaluation metrics
│   └── utils.py      # Utility functions
├── tests/            # Unit tests
├── docs/             # Architecture and algorithm documentation
├── requirements.txt  # Python dependencies
├── pyproject.toml    # Project metadata and configuration
├── Makefile          # Common tasks
└── Dockerfile        # Container image definition
```

## Project Structure

- **`configs/`** — YAML hyperparameter and experiment configurations
- **`src/agent0/`** — Main package with agents, RL modules, tools, data handling, and training
- **`docs/`** — Architecture notes and algorithm descriptions
- **`tests/`** — Unit tests for metrics and utilities
- **`.github/workflows/`** — GitHub Actions CI pipeline for automated testing

## Configuration

Edit `configs/default.yaml` to customize:
- Model architecture
- Training hyperparameters
- Data loading options
- RL algorithm settings

## Testing

Tests are run automatically on push/PR via GitHub Actions (Python 3.10 & 3.11).

Run tests locally:
```bash
python -m pytest tests/ -v
```

## Development

Code formatting and linting:
```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint code
flake8 src/ tests/
```

## Docker

Build and run in a container:
```bash
docker build -t agent0 .
docker run -it agent0 python src/agent0/train.py --config configs/default.yaml --mode debug
```

## License

This project uses the MIT license. See [`LICENSE`](LICENSE) for details.

## Contributing

Contributions are welcome! Please ensure:
- Tests pass: `make test`
- Code is formatted: `black src/`
- Type hints are provided for new functions

## Related Work

For more information on the self-evolutionary framework, see the documentation in `docs/` and references in the paper.

