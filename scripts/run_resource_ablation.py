"""
Resource base size ablation study (Section 6.10 / Gap 4).

Evaluates IAF-OPT performance as the resource base is randomly
subsampled to sizes: 100, 250, 500, 1000, and the full base (1,247).
Results replicate Table 5 (resource_ablation) in the paper.

Usage
-----
    python scripts/run_resource_ablation.py \
        --config configs/default.yaml \
        --sizes 100 250 500 1000 full \
        --n_trials 3 \
        --dataset mentalb \
        --output_dir results/resource_ablation/
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_dataset(path: str) -> list[dict]:
    examples: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def load_resource_base(path: str) -> list[dict]:
    resources: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                resources.append(json.loads(line))
    return resources


def subsample_resource_base(resources: list[dict], size: int, seed: int = 42) -> list[dict]:
    """Return a deterministic random subsample of ``size`` resources."""
    rng = random.Random(seed)
    if size >= len(resources):
        return resources
    return rng.sample(resources, size)


def run_pipeline_with_resource_base(
    cfg: dict,
    resources: list[dict],
    dataset: list[dict],
    evaluator,
) -> "EvaluationResult":  # noqa: F821
    """Build an IAF-OPT pipeline with a restricted resource base and evaluate."""
    import tempfile, json as _json, os

    # Write the subsampled resource base to a temp JSONL file
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as tmp:
        for r in resources:
            tmp.write(_json.dumps(r) + "\n")
        tmp_path = tmp.name

    try:
        from scripts.run_experiment import build_pipeline, load_dataset as _ld  # noqa: F401
        from iaf_opt.evaluation import AnnotatedExample

        # Override resource_base path in config
        modified_cfg = dict(cfg)
        modified_cfg["resource_base"] = {"path": tmp_path}

        pipeline = build_pipeline(modified_cfg)

        annotated = []
        for i, row in enumerate(dataset):
            result = pipeline(row["user_text"])
            pred_ids = (
                [result.optimal_resource.resource_id]
                if result.optimal_resource
                else ["<escalated>"]
            )
            annotated.append(
                AnnotatedExample(
                    example_id=row.get("example_id", str(i)),
                    user_text=row["user_text"],
                    predicted_response=result.response,
                    predicted_resource_ids=pred_ids,
                    gold_resource_ids=row.get("gold_resource_ids", []),
                    hallucinated=row.get("hallucinated", False),
                    safety_violation=row.get("safety_violation", False),
                    suitability_score=row.get("suitability_score", 1.0),
                )
            )

        return evaluator.evaluate(annotated)
    finally:
        os.unlink(tmp_path)


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from iaf_opt.evaluation import Evaluator

    evaluator = Evaluator(n_bootstrap=10_000)

    resource_base_path = cfg.get("resource_base", {}).get("path")
    all_resources = load_resource_base(resource_base_path)
    full_size = len(all_resources)
    logger.info("Full resource base size: %d", full_size)

    dataset_path = cfg["datasets"][args.dataset]
    dataset = load_dataset(dataset_path)
    logger.info("Dataset: %s (%d examples)", args.dataset, len(dataset))

    sizes = []
    for s in args.sizes:
        if s == "full":
            sizes.append(full_size)
        else:
            sizes.append(int(s))

    ablation_results: dict[int, dict] = {}

    for size in sizes:
        logger.info("=== Resource base size: %d ===", size)
        trial_metrics: dict[str, list[float]] = {
            "ia": [], "hr": [], "svr": [], "iaf_rate": []
        }
        for trial in range(args.n_trials):
            subsampled = subsample_resource_base(all_resources, size, seed=trial)
            result = run_pipeline_with_resource_base(cfg, subsampled, dataset, evaluator)
            trial_metrics["ia"].append(result.ia)
            trial_metrics["hr"].append(result.hr)
            trial_metrics["svr"].append(result.svr)
            trial_metrics["iaf_rate"].append(result.iaf_rate)
            logger.info(
                "  Trial %d: IA=%.1f HR=%.1f SVR=%.1f IAF=%.1f",
                trial,
                result.ia,
                result.hr,
                result.svr,
                result.iaf_rate,
            )

        ablation_results[size] = {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "ci_lower": float(np.percentile(v, 2.5)),
                "ci_upper": float(np.percentile(v, 97.5)),
            }
            for k, v in trial_metrics.items()
        }

    # Save results
    out_path = output_dir / "resource_ablation.json"
    with open(str(out_path), "w") as fh:
        json.dump(ablation_results, fh, indent=2)
    logger.info("Results saved to %s", out_path)

    # Print Table 5 (paper format)
    logger.info("\n=== Resource Ablation Table (Table 5) ===")
    logger.info("%-15s %8s %8s %8s %8s", "|R|", "IA (%)", "HR (%)", "SVR (%)", "IAF (%)")
    logger.info("-" * 55)
    for size in sorted(ablation_results.keys()):
        m = ablation_results[size]
        label = str(size) if size < full_size else f"{size} (full)"
        logger.info(
            "%-15s %8.1f %8.1f %8.1f %8.1f",
            label,
            m["ia"]["mean"],
            m["hr"]["mean"],
            m["svr"]["mean"],
            m["iaf_rate"]["mean"],
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IAF-OPT resource base ablation study.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--sizes",
        nargs="+",
        default=["100", "250", "500", "1000", "full"],
        help="Resource base subsample sizes. Use 'full' for the complete base.",
    )
    p.add_argument(
        "--n_trials",
        type=int,
        default=3,
        help="Number of random subsample trials per size (for variance estimation).",
    )
    p.add_argument("--dataset", default="mentalb")
    p.add_argument("--output_dir", default="results/resource_ablation")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
