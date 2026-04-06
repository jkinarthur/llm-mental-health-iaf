"""
Fine-tune the MentalBERT state encoder on CounselChat / MentalBBoard.

Training objective: contrastive learning (MultipleNegativesRankingLoss)
over (user_input, gold_intervention_description) pairs so that the
encoder maps inputs toward their clinically appropriate intervention.

Usage
-----
    python train/train_encoder.py \
        --train_file data/counselchat_train.jsonl \
        --val_file   data/counselchat_val.jsonl   \
        --output_dir checkpoints/encoder           \
        --epochs 5                                 \
        --batch_size 32
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from iaf_opt.encoder import StateEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Dataset
# =============================================================================


class MentalHealthPairDataset(Dataset):
    """JSONL dataset of (user_input, intervention_description) pairs.

    Each line must be a JSON object with keys:
      - ``user_text``: the user utterance.
      - ``intervention_text``: description of the gold intervention.
      - ``label``:  1 for a positive (appropriate) pair, 0 for a hard negative.
    """

    def __init__(self, path: str, tokenizer, max_length: int = 512) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: list[dict] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        enc_user = self.tokenizer(
            ex["user_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        enc_inter = self.tokenizer(
            ex["intervention_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "user_input_ids":       enc_user["input_ids"].squeeze(0),
            "user_attention_mask":  enc_user["attention_mask"].squeeze(0),
            "inter_input_ids":      enc_inter["input_ids"].squeeze(0),
            "inter_attention_mask": enc_inter["attention_mask"].squeeze(0),
            "label": torch.tensor(float(ex.get("label", 1)), dtype=torch.float32),
        }


# =============================================================================
# Loss
# =============================================================================


def cosine_contrastive_loss(
    z_user: torch.Tensor,
    z_inter: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """Contrastive loss over cosine similarity."""
    cos_sim = torch.nn.functional.cosine_similarity(z_user, z_inter, dim=-1)
    pos_loss = (1 - cos_sim) ** 2
    neg_loss = torch.clamp(cos_sim - margin, min=0.0) ** 2
    loss = labels * pos_loss + (1 - labels) * neg_loss
    return loss.mean()


# =============================================================================
# Training loop
# =============================================================================


def train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training on device: %s", device)

    encoder = StateEncoder(
        model_name_or_path=args.model_name,
        output_dim=args.output_dim,
        dropout_p=args.dropout_p,
    ).to(device)

    tokenizer = encoder.tokenizer

    train_ds = MentalHealthPairDataset(args.train_file, tokenizer)
    val_ds = MentalHealthPairDataset(args.val_file, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        encoder.train()
        total_train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            z_user = encoder(
                batch["user_input_ids"].to(device),
                batch["user_attention_mask"].to(device),
            )
            z_inter = encoder(
                batch["inter_input_ids"].to(device),
                batch["inter_attention_mask"].to(device),
            )
            loss = cosine_contrastive_loss(z_user, z_inter, batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()

        avg_train = total_train_loss / len(train_loader)

        # ── Validate ───────────────────────────────────────────────────
        encoder.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                z_user = encoder(
                    batch["user_input_ids"].to(device),
                    batch["user_attention_mask"].to(device),
                )
                z_inter = encoder(
                    batch["inter_input_ids"].to(device),
                    batch["inter_attention_mask"].to(device),
                )
                loss = cosine_contrastive_loss(z_user, z_inter, batch["label"].to(device))
                total_val_loss += loss.item()
        avg_val = total_val_loss / len(val_loader)

        logger.info("Epoch %d/%d  train_loss=%.4f  val_loss=%.4f", epoch, args.epochs, avg_train, avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            encoder.backbone.save_pretrained(str(output_dir / "backbone"))
            tokenizer.save_pretrained(str(output_dir / "backbone"))
            torch.save(encoder.projection.state_dict(), str(output_dir / "projection.pt"))
            logger.info("  → New best model saved to %s", output_dir)

    logger.info("Training complete. Best val loss: %.4f", best_val_loss)


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune the IAF-OPT state encoder.")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--output_dir", default="checkpoints/encoder")
    p.add_argument("--model_name", default="mental/mental-bert-base-uncased")
    p.add_argument("--output_dim", type=int, default=256)
    p.add_argument("--dropout_p", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
