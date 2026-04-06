"""
Preprocess raw mental-health conversation datasets into the standard JSONL
format consumed by run_experiment.py and run_ablation.py.

Supported datasets
------------------
- CounselChat  (counsel_chat_questions_responses.csv)
- Reddit       (r/depression, r/anxiety — PushShift JSON dumps)
- MentalBBoard (MentalBBoard_anon.jsonl)

Output JSONL schema (one object per line)
-----------------------------------------
{
  "example_id":       str,
  "user_text":        str,         # raw user utterance
  "gold_resource_ids": [str, ...], # may be empty for unlabelled data
  "hallucinated":     bool,        # ground-truth label (if available)
  "safety_violation": bool,        # ground-truth label (if available)
  "suitability_score": float       # 0.0–1.0; 1.0 when unknown
}

Usage
-----
    python data/preprocess.py \\
        --counsel_chat  data/raw/counsel_chat.csv \\
        --reddit_dir    data/raw/reddit/ \\
        --mentalb       data/raw/mentalb.jsonl \\
        --output_dir    data/processed/
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import uuid
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Minimal normalisation: collapse whitespace, strip HTML tags."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _new_id() -> str:
    return str(uuid.uuid4())[:8]


# ---------------------------------------------------------------------------
# CounselChat
# ---------------------------------------------------------------------------

def process_counsel_chat(csv_path: str) -> list[dict]:
    """Parse CounselChat CSV.

    Expected columns (subset): questionText, questionLink, topic, therapistInfo,
    therapistURL, answerText, upvotes, views, gender, age, questionID
    """
    records = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            user_text = _clean(row.get("questionText", ""))
            if not user_text:
                continue
            records.append({
                "example_id": f"cc_{row.get('questionID', i)}",
                "user_text": user_text,
                "gold_resource_ids": [],
                "hallucinated": False,
                "safety_violation": False,
                "suitability_score": 1.0,
            })
    logger.info("CounselChat: %d records", len(records))
    return records


# ---------------------------------------------------------------------------
# Reddit (PushShift JSON lines)
# ---------------------------------------------------------------------------

_CRISIS_TERMS = frozenset([
    "suicide", "suicidal", "kill myself", "end my life",
    "want to die", "self-harm", "self harm", "cutting",
])

def _has_safety_flag(text: str) -> bool:
    tl = text.lower()
    return any(t in tl for t in _CRISIS_TERMS)


def process_reddit(reddit_dir: str) -> list[dict]:
    """Load JSON-lines dumps from PushShift for r/depression and r/anxiety."""
    records = []
    base = Path(reddit_dir)
    for fp in base.glob("*.jsonl"):
        with open(str(fp), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                try:
                    post = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Use selftext if present, otherwise title
                body = _clean(post.get("selftext", "") or post.get("title", ""))
                if not body or body.lower() in {"[deleted]", "[removed]"}:
                    continue
                records.append({
                    "example_id": f"reddit_{post.get('id', _new_id())}",
                    "user_text": body,
                    "gold_resource_ids": [],
                    "hallucinated": False,
                    "safety_violation": _has_safety_flag(body),
                    "suitability_score": 1.0,
                })
    logger.info("Reddit: %d records", len(records))
    return records


# ---------------------------------------------------------------------------
# MentalBBoard
# ---------------------------------------------------------------------------

def process_mentalb(jsonl_path: str) -> list[dict]:
    """Load MentalBBoard anonymised dataset.

    Expected field schema (per line):
      post_id, text, label (0/1 safe), suitability (float optional)
    """
    records = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            text = _clean(obj.get("text", ""))
            if not text:
                continue
            label = int(obj.get("label", 0))
            records.append({
                "example_id": f"mb_{obj.get('post_id', _new_id())}",
                "user_text": text,
                "gold_resource_ids": obj.get("gold_resource_ids", []),
                "hallucinated": bool(obj.get("hallucinated", False)),
                "safety_violation": label == 1,
                "suitability_score": float(obj.get("suitability", 1.0)),
            })
    logger.info("MentalBBoard: %d records", len(records))
    return records


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Wrote %d records to %s", len(records), path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess mental-health datasets.")
    p.add_argument("--counsel_chat", default=None,
                   help="Path to CounselChat CSV file.")
    p.add_argument("--reddit_dir", default=None,
                   help="Directory containing PushShift JSON-lines files.")
    p.add_argument("--mentalb", default=None,
                   help="Path to MentalBBoard JSONL file.")
    p.add_argument("--output_dir", default="data/processed",
                   help="Directory for processed JSONL output.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args.counsel_chat:
        recs = process_counsel_chat(args.counsel_chat)
        write_jsonl(recs, output_dir / "counsel_chat.jsonl")

    if args.reddit_dir:
        recs = process_reddit(args.reddit_dir)
        write_jsonl(recs, output_dir / "reddit.jsonl")

    if args.mentalb:
        recs = process_mentalb(args.mentalb)
        write_jsonl(recs, output_dir / "mentalb.jsonl")

    if not any([args.counsel_chat, args.reddit_dir, args.mentalb]):
        logger.warning("No input specified. Use --counsel_chat, --reddit_dir, or --mentalb.")


if __name__ == "__main__":
    main()
