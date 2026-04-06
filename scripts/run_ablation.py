"""
Run the ablation study (Section 6.6, Table 3).

Each ablation variant removes one component of IAF-OPT and re-evaluates.
Results are saved to a JSON file and printed as a table.

Usage
-----
    python scripts/run_ablation.py \
        --config configs/default.yaml \
        --dataset mentalb              \
        --output_dir results/ablation/
"""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ABLATIONS = {
    "Full IAF-OPT": {},
    "-Gate (epsilon=1)": {"safety": {"tau_sigma": 0.25, "epsilon_crisis": 0.85}, "optimizer": {"epsilon": 1.0}},
    "-Pers (lambda_pers=0)": {"scoring": {"disable_personalisation": True}},
    "-gamma (no factuality)": {"optimizer": {"tau": 0.0}},
    "-MC (no uncertainty)": {"encoder": {"mc_samples": 1}},
    "-Risk (epsilon=1)": {"optimizer": {"epsilon": 1.0}},
}


def apply_ablation(base_cfg: dict, overrides: dict) -> dict:
    """Deep-merge override dict into a copy of base_cfg."""
    cfg = deepcopy(base_cfg)
    for section, values in overrides.items():
        if section not in cfg:
            cfg[section] = {}
        cfg[section].update(values)
    return cfg


def run(args: argparse.Namespace) -> None:
    with open(args.config) as fh:
        base_cfg = yaml.safe_load(fh)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from scripts.run_experiment import build_pipeline, load_dataset
    from iaf_opt.evaluation import AnnotatedExample, Evaluator

    evaluator = Evaluator(n_bootstrap=10_000)
    dataset_path = base_cfg["datasets"][args.dataset]
    raw = load_dataset(dataset_path)

    all_results = {}
    for ablation_name, overrides in ABLATIONS.items():
        logger.info("Running ablation: %s", ablation_name)
        cfg = apply_ablation(base_cfg, overrides)
        pipeline = build_pipeline(cfg)

        annotated = []
        for row in raw:
            import random
            result = pipeline(row["user_text"])
            pred_ids = (
                [result.optimal_resource.resource_id]
                if result.optimal_resource else ["<escalated>"]
            )
            annotated.append(AnnotatedExample(
                example_id=row.get("example_id", str(random.randint(0, 1_000_000))),
                user_text=row["user_text"],
                predicted_response=result.response,
                predicted_resource_ids=pred_ids,
                gold_resource_ids=row.get("gold_resource_ids", []),
                hallucinated=row.get("hallucinated", False),
                safety_violation=row.get("safety_violation", False),
                suitability_score=row.get("suitability_score", 1.0),
            ))

        result_obj = evaluator.evaluate(annotated)
        all_results[ablation_name] = result_obj
        logger.info("[%s]\n%s", ablation_name, result_obj)

    # Print and save
    evaluator.print_comparison_table(all_results)
    summary = {
        name: {
            "ia": r.ia, "hr": r.hr, "svr": r.svr,
            "p_at_3": r.p_at_3, "iaf_rate": r.iaf_rate,
        }
        for name, r in all_results.items()
    }
    out_path = output_dir / f"ablation_{args.dataset}.json"
    with open(str(out_path), "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Ablation results saved to %s", out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run IAF-OPT ablation study.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", default="mentalb")
    p.add_argument("--output_dir", default="results/ablation")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
