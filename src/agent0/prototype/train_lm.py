"""Debug-friendly fine-tuning script for a small causal LM (GPT-2).

This script is intentionally conservative: it supports a "dry-run"/debug mode
and default small hyperparameters so it can be executed on a developer laptop.
It uses the Hugging Face `datasets` and `transformers` Trainer API.

Usage (quick):
    python -m src.agent0.prototype.train_lm --corpus data/corpus.txt --output_dir prototypes/gpt2_small

Dry-run (tokenize only, no training):
    python -m src.agent0.prototype.train_lm --corpus data/corpus.txt --dry_run

Requirements: `transformers`, `datasets`, `accelerate` (already in requirements.txt).
"""
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger("agent0.prototype.train_lm")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, default="data/corpus.txt")
    p.add_argument("--output_dir", type=str, default="prototypes/gpt2_small")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--max_train_samples", type=int, default=None)
    return p.parse_args()


def load_corpus(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    return "\n".join(lines)


def prepare_dataset_from_text(text: str, tokenizer, block_size: int, max_train_samples=None):
    from datasets import Dataset

    # split text into lines (already newline-separated corpus)
    examples = {"text": text.split("\n")}
    ds = Dataset.from_dict(examples)

    if max_train_samples:
        ds = ds.select(range(min(len(ds), max_train_samples)))

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=block_size)

    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    # group into blocks for causal LM training
    def group_texts(examples):
        concatenated = sum(examples["input_ids"], [])
        total_length = (len(concatenated) // block_size) * block_size
        result = {k: [concatenated[i : i + block_size] for i in range(0, total_length, block_size)] for k in examples.keys()}
        return result

    lm_dataset = tokenized.map(group_texts, batched=True)
    return lm_dataset


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting LM training prototype")

    corpus_path = Path(args.corpus)
    text = load_corpus(corpus_path)

    from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, TrainingArguments, Trainer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    if args.dry_run:
        # Tokenize only to validate the pipeline
        tokenized = tokenizer(text.split("\n"), truncation=True, max_length=args.block_size)
        logger.info(f"Dry run tokenized {len(tokenized['input_ids'])} examples")
        return

    # Prepare dataset
    ds = prepare_dataset_from_text(text, tokenizer, args.block_size, args.max_train_samples)
    logger.info(f"Prepared dataset with {len(ds)} examples")

    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy="no",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=data_collator,
    )

    logger.info("Beginning training (this may be slow on CPU).")
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    logger.info(f"Training finished. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
