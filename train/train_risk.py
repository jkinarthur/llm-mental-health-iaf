"""
Train the RoBERTa-based risk classifier h_ν (Section 4.3).

The classifier receives a (user_text, resource_description) pair and
outputs P(risk > threshold) ∈ [0, 1].  Training uses clinician-labelled
vignettes annotated with binary safety violation labels.

Usage
-----
    python train/train_risk.py \
        --train_file data/risk_train.jsonl \
        --val_file   data/risk_val.jsonl   \
        --output_dir checkpoints/risk_clf
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class RiskDataset(Dataset):
    """JSONL dataset for risk classification.

    Expected fields per line:
      - ``user_text``: user utterance
      - ``resource_text``: resource description
      - ``label``: 1 = high risk, 0 = safe
    """

    def __init__(self, path: str, tokenizer, max_length: int = 512) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["user_text"],
            ex["resource_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(ex["label"], dtype=torch.long),
        }


def train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training risk classifier on %s", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    ).to(device)

    train_loader = DataLoader(
        RiskDataset(args.train_file, tokenizer), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        RiskDataset(args.val_file, tokenizer), batch_size=args.batch_size
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["label"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out.loss.item()

        # ── Validate ───────────────────────────────────────────────────
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                preds = out.logits.argmax(dim=-1)
                correct += (preds == batch["label"].to(device)).sum().item()
                total += len(batch["label"])
        acc = correct / total
        logger.info(
            "Epoch %d/%d  loss=%.4f  val_acc=%.4f",
            epoch, args.epochs, total_loss / len(train_loader), acc,
        )
        if acc > best_val_acc:
            best_val_acc = acc
            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            logger.info("  → Saved best model (val_acc=%.4f)", acc)

    logger.info("Done. Best val accuracy: %.4f", best_val_acc)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train IAF-OPT risk classifier.")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--output_dir", default="checkpoints/risk_clf")
    p.add_argument("--model_name", default="roberta-base")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
