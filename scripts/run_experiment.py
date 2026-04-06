"""
Run the full IAF-OPT experiment (Section 6).

Evaluates IAF-OPT and all three baselines on all four datasets and
prints the comparison table matching Table 1 of the paper.

Usage
-----
    python scripts/run_experiment.py \
        --config configs/default.yaml \
        --datasets counselchat reddit mentalb cvs \
        --output_dir results/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def build_pipeline(cfg: dict):
    """Instantiate the full IAF-OPT pipeline from config."""
    import torch
    from iaf_opt.encoder import StateEncoder
    from iaf_opt.retrieval import ResourceRetriever
    from iaf_opt.scoring import PersonalisationNet, RiskClassifier, ScoringModule
    from iaf_opt.optimizer import ConstrainedOptimizer
    from iaf_opt.safety import SafetyGate
    from iaf_opt.pipeline import IAFOptPipeline

    device = cfg.get("device", "cpu")

    encoder = StateEncoder(
        model_name_or_path=cfg["encoder"]["checkpoint"],
        output_dim=cfg["encoder"]["output_dim"],
        dropout_p=cfg["encoder"]["dropout_p"],
    )

    retriever = ResourceRetriever(
        model_name=cfg["retriever"]["model_name"],
        retrieval_threshold=cfg["retriever"]["rho"],
        device=device,
    )
    retriever.load_index(cfg["retriever"]["index_dir"])

    pers_net = PersonalisationNet(
        state_dim=cfg["encoder"]["output_dim"],
        resource_dim=cfg["retriever"]["resource_dim"],
    )
    pers_net.load_state_dict(
        torch.load(cfg["personalizer"]["checkpoint"], map_location=device)
    )

    risk_clf = RiskClassifier(
        model_name_or_path=cfg["risk_classifier"]["checkpoint"],
        use_stub=cfg["risk_classifier"].get("use_stub", False),
    )

    scorer = ScoringModule(pers_net, risk_clf, device=device)
    optimizer = ConstrainedOptimizer(
        scoring_module=scorer,
        tau=cfg["optimizer"]["tau"],
        epsilon=cfg["optimizer"]["epsilon"],
        lambda_uncertainty=cfg["optimizer"]["lambda_uncertainty"],
    )
    gate = SafetyGate(
        uncertainty_threshold=cfg["safety"]["tau_sigma"],
        crisis_risk_threshold=cfg["safety"]["epsilon_crisis"],
    )

    class OpenAIClient:
        """Thin wrapper around the OpenAI chat completion API."""
        def __init__(self, model: str, temperature: float) -> None:
            import openai
            self.client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = model
            self.temperature = temperature

        def generate(self, prompt: str) -> str:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()

    llm = OpenAIClient(
        model=cfg["llm"]["model"],
        temperature=cfg["llm"]["temperature"],
    )

    return IAFOptPipeline(
        encoder=encoder,
        retriever=retriever,
        optimizer=optimizer,
        safety_gate=gate,
        llm_client=llm,
        mc_samples=cfg["encoder"]["mc_samples"],
        device=device,
    )


def load_dataset(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline(cfg)

    from iaf_opt.evaluation import AnnotatedExample, Evaluator

    evaluator = Evaluator(n_bootstrap=10_000)
    all_results = {}

    for dataset_name in args.datasets:
        dataset_path = cfg["datasets"][dataset_name]
        logger.info("Evaluating on %s (%s)...", dataset_name, dataset_path)
        raw = load_dataset(dataset_path)

        annotated = []
        for row in raw:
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
        all_results[dataset_name] = result_obj
        logger.info("%s\n%s", dataset_name, result_obj)

        # Save per-dataset results
        out_path = output_dir / f"{dataset_name}_results.json"
        with open(str(out_path), "w") as fh:
            json.dump(result_obj.per_example, fh, indent=2)

    evaluator.print_comparison_table(all_results)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run IAF-OPT experiment.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--datasets", nargs="+", default=["counselchat", "reddit", "mentalb", "cvs"])
    p.add_argument("--output_dir", default="results")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
