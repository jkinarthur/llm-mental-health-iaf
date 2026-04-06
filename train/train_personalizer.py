"""
Train the personalisation network φ_ω (Section 4.3).

Receives (state_embedding, resource_embedding) pairs labelled by
clinicians as clinically suitable (1) or unsuitable (0) for the
given user profile.

Usage
-----
    python train/train_personalizer.py \
        --train_file data/pers_train.jsonl \
        --val_file   data/pers_val.jsonl   \
        --encoder_dir checkpoints/encoder  \
        --output_dir  checkpoints/personalizer
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sentence_transformers import SentenceTransformer

from iaf_opt.encoder import StateEncoder
from iaf_opt.scoring import PersonalisationNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class PersDataset(Dataset):
    """Dataset of (user_text, resource_text, label) triples.

    JSONL fields: ``user_text``, ``resource_text``, ``label`` (0/1).
    Embeddings are pre-computed at construction time.
    """

    def __init__(
        self,
        path: str,
        state_encoder: StateEncoder,
        sbert: SentenceTransformer,
        device: str,
    ) -> None:
        self.data = []
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]

        logger.info("Pre-computing embeddings for %d examples...", len(rows))
        for row in rows:
            z = state_encoder.encode(row["user_text"], device=device).squeeze(0)
            e_r = torch.tensor(
                sbert.encode(row["resource_text"], normalize_embeddings=True),
                dtype=torch.float32,
            )
            self.data.append((z.cpu(), e_r, float(row["label"])))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        z, e_r, label = self.data[idx]
        return z, e_r, torch.tensor(label, dtype=torch.float32)


def train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = StateEncoder(model_name_or_path=args.encoder_dir, output_dim=args.state_dim)
    encoder.eval().to(device)
    sbert = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    train_ds = PersDataset(args.train_file, encoder, sbert, device)
    val_ds = PersDataset(args.val_file, encoder, sbert, device)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    net = PersonalisationNet(state_dim=args.state_dim, resource_dim=768).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCELoss()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        net.train()
        total_loss = 0.0
        for z, e_r, label in train_loader:
            z, e_r, label = z.to(device), e_r.to(device), label.to(device)
            optimizer.zero_grad()
            pred = net(z, e_r)
            loss = loss_fn(pred, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for z, e_r, label in val_loader:
                z, e_r, label = z.to(device), e_r.to(device), label.to(device)
                pred = net(z, e_r)
                val_loss += loss_fn(pred, label).item()

        avg_val = val_loss / len(val_loader)
        logger.info(
            "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f",
            epoch, args.epochs, total_loss / len(train_loader), avg_val,
        )
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(net.state_dict(), str(output_dir / "personalizer.pt"))
            logger.info("  → Saved best personalizer")

    logger.info("Done. Best val loss: %.4f", best_val_loss)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train personalisation network.")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--encoder_dir", default="checkpoints/encoder/backbone")
    p.add_argument("--output_dir", default="checkpoints/personalizer")
    p.add_argument("--state_dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
