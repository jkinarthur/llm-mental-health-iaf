"""
Build and persist the curated clinical resource base used by ResourceRetriever.

The resource base is a JSONL file where each line is a JSON object with the
fields defined in ``iaf_opt.retrieval.Resource``.  This script

1. Loads the raw resource JSONL.
2. Validates required fields.
3. Encodes each resource with the SBERT model.
4. Saves the serialised index (``resource_index.pkl``) ready for runtime.

Input JSONL schema (one resource per line)
------------------------------------------
{
  "resource_id":          str,
  "title":                str,
  "description":          str,
  "indication_profile":   [str, ...],
  "severity_range":       [float, float],   # [min, max] on 0-1 scale
  "contraindications":    [str, ...],
  "is_peer_reviewed":     bool,
  "clinical_risk_rating": float             # 0-1; higher = riskier
}

Usage
-----
    python data/build_resource_base.py \\
        --input   data/resources/resource_base.jsonl \\
        --output  data/resources/resource_index.pkl  \\
        --model   sentence-transformers/all-mpnet-base-v2
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {
    "resource_id", "title", "description",
    "indication_profile", "severity_range",
    "contraindications", "is_peer_reviewed", "clinical_risk_rating",
}


def load_raw_resources(jsonl_path: str) -> list[dict]:
    records = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping line %d — JSON error: %s", i, exc)
                continue
            missing = REQUIRED_FIELDS - set(rec)
            if missing:
                logger.warning("Skipping resource at line %d — missing: %s", i, missing)
                continue
            # Coerce types
            rec["is_peer_reviewed"] = bool(rec["is_peer_reviewed"])
            rec["clinical_risk_rating"] = float(rec["clinical_risk_rating"])
            rec["severity_range"] = [float(v) for v in rec["severity_range"]]
            records.append(rec)
    logger.info("Loaded %d valid resources from %s", len(records), jsonl_path)
    return records


def build_and_save(raw: list[dict], output_path: str, sbert_model: str) -> None:
    from iaf_opt.retrieval import Resource, ResourceRetriever

    resources = []
    for rec in raw:
        resources.append(Resource(
            resource_id=rec["resource_id"],
            title=rec["title"],
            description=rec["description"],
            indication_profile=list(rec["indication_profile"]),
            severity_range=(rec["severity_range"][0], rec["severity_range"][1]),
            contraindications=list(rec["contraindications"]),
            is_peer_reviewed=rec["is_peer_reviewed"],
            clinical_risk_rating=rec["clinical_risk_rating"],
            embedding=None,       # filled by ResourceRetriever.build_index()
        ))

    retriever = ResourceRetriever(model_name=sbert_model)
    retriever.build_index(resources)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    retriever.save_index(str(out))
    logger.info("Index with %d resources saved to %s", len(resources), out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build IAF-OPT resource index.")
    p.add_argument("--input",  default="data/resources/resource_base.jsonl",
                   help="Path to raw resource JSONL file.")
    p.add_argument("--output", default="data/resources/resource_index.pkl",
                   help="Path for the output .pkl index file.")
    p.add_argument("--model",  default="sentence-transformers/all-mpnet-base-v2",
                   help="SBERT model name for encoding resource descriptions.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raw = load_raw_resources(args.input)
    if not raw:
        raise SystemExit("No valid resources found. Aborting.")
    build_and_save(raw, args.output, args.model)
