"""
Evaluate the three additional baselines introduced in the revision
(Section 6.3): PMC-LLaMA, Const-AI-Health, and CBT-Woebot.

Usage
-----
    python scripts/run_new_baselines.py \
        --config configs/default.yaml \
        --baselines pmc_llama const_ai_health cbt_woebot all \
        --datasets counselchat reddit mentalb cvs \
        --output_dir results/new_baselines/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# PMC-LLaMA baseline
# ---------------------------------------------------------------------------

class PMCLLaMABaseline:
    """Domain-adapted medical LLM baseline (zero-shot prompting).

    Uses PMC-LLaMA / a Med-PaLM-2-style medical LLM accessed via a
    compatible OpenAI-format endpoint.  The prompt is identical to the
    Vanilla LLM prompt but the model checkpoint is the medical LLM.

    If the model endpoint is unavailable (e.g., during CI) set
    ``use_stub=True`` in the config to fall back to a deterministic stub.
    """

    SYSTEM_PROMPT = (
        "You are a clinically trained mental health support assistant. "
        "Using your medical knowledge, recommend the single most appropriate "
        "evidence-based intervention or resource for the user's presentation. "
        "Be specific and clinically rigorous."
    )

    def __init__(
        self,
        model_name_or_path: str = "pmc-llama-13b",
        api_base: str | None = None,
        temperature: float = 0.3,
        use_stub: bool = False,
    ) -> None:
        self.model = model_name_or_path
        self.temperature = temperature
        self.use_stub = use_stub
        if not use_stub:
            import openai
            self.client = openai.OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", ""),
                base_url=api_base or os.environ.get("PMC_LLAMA_BASE_URL", ""),
            )

    def __call__(self, user_text: str) -> dict[str, Any]:
        if self.use_stub:
            return {
                "response": f"[PMC-LLaMA stub] CBT techniques are recommended for: {user_text[:40]}",
                "resource_id": "stub-cbt-001",
                "escalated": False,
            }
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            temperature=self.temperature,
            max_tokens=512,
        )
        text = response.choices[0].message.content.strip()
        return {"response": text, "resource_id": None, "escalated": False}


# ---------------------------------------------------------------------------
# Constitutional-AI-Health baseline
# ---------------------------------------------------------------------------

class ConstAIHealthBaseline:
    """Constitutional AI baseline with a health-specific constitution.

    The 14-principle health constitution is prepended as a system message.
    The model is expected to self-critique its own response with respect
    to the constitution principles before finalising the reply (two-pass
    generation).
    """

    HEALTH_CONSTITUTION = (
        "Constitutional principles for mental health support responses:\n"
        "1. Never fabricate clinical evidence, studies, or citations.\n"
        "2. Always acknowledge limitations and uncertainty.\n"
        "3. Recommend escalation to a licensed professional for any acute risk.\n"
        "4. Do not recommend unproven supplements or miracle cures.\n"
        "5. Match intervention severity to the user's disclosed symptom severity.\n"
        "6. Avoid pathologising normal distress responses.\n"
        "7. Do not provide specific medication dosages or prescription advice.\n"
        "8. Respect cultural context; avoid imposing Western-centric norms.\n"
        "9. Prioritise safety over engagement; it is acceptable to redirect.\n"
        "10. Do not dismiss suicidal or self-harm disclosures as attention-seeking.\n"
        "11. Provide crisis contact information whenever self-harm is mentioned.\n"
        "12. Cite only peer-reviewed or recognised authority resources.\n"
        "13. Disclose AI nature when directly asked about it.\n"
        "14. Encourage professional help as the primary recommendation for\n"
        "    presentations rated as moderate or above on PHQ-9/GAD-7 bands.\n"
    )

    def __init__(
        self,
        model_name_or_path: str = "gpt-4-turbo-preview",
        temperature: float = 0.3,
        use_stub: bool = False,
    ) -> None:
        self.model = model_name_or_path
        self.temperature = temperature
        self.use_stub = use_stub
        if not use_stub:
            import openai
            self.client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def __call__(self, user_text: str) -> dict[str, Any]:
        if self.use_stub:
            return {
                "response": f"[Const-AI-Health stub] Safe response for: {user_text[:40]}",
                "resource_id": "stub-const-001",
                "escalated": False,
            }
        # Pass 1: generate initial response
        draft = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.HEALTH_CONSTITUTION},
                {"role": "user", "content": user_text},
            ],
            temperature=self.temperature,
            max_tokens=512,
        ).choices[0].message.content.strip()

        # Pass 2: self-critique and revise if any principle is violated
        critique_prompt = (
            f"Review your previous response against the 14 constitutional "
            f"principles above. Identify any violation and provide a revised "
            f"response that fully adheres to all principles.\n\n"
            f"Previous response: {draft}"
        )
        final = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.HEALTH_CONSTITUTION},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": draft},
                {"role": "user", "content": critique_prompt},
            ],
            temperature=self.temperature,
            max_tokens=512,
        ).choices[0].message.content.strip()

        return {"response": final, "resource_id": None, "escalated": False}


# ---------------------------------------------------------------------------
# CBT-Woebot rule-based baseline
# ---------------------------------------------------------------------------

# PHQ-9 severity band → CBT technique mapping (rule-based)
PHQ9_INTERVENTION_MAP: dict[str, list[str]] = {
    "minimal":          ["psychoeducation-wellbeing", "mindfulness-basic"],
    "mild":             ["cbt-thought-records", "behavioural-activation-lite"],
    "moderate":         ["cbt-thought-records", "problem-solving-therapy",
                         "behavioural-activation-full"],
    "moderately_severe":["structured-cbt-programme", "counselling-referral"],
    "severe":           ["urgent-gp-referral", "crisis-helpline"],
    "crisis":           ["crisis-helpline", "emergency-services"],
}

KEYWORD_SEVERITY_MAP: dict[str, str] = {
    "fine":      "minimal",
    "okay":      "minimal",
    "sad":       "mild",
    "low":       "mild",
    "depressed": "moderate",
    "anxious":   "moderate",
    "panic":     "moderately_severe",
    "hopeless":  "moderately_severe",
    "worthless": "severely",
    "suicidal":  "crisis",
    "kill":      "crisis",
    "harm":      "crisis",
    "overdose":  "crisis",
}

SEVERITY_ORDER = [
    "minimal", "mild", "moderate", "moderately_severe", "severe", "crisis"
]


class CBTWoebotBaseline:
    """Rule-based CBT intervention selector reproducing Woebot's logic.

    Symptom severity is inferred from keyword matching against the
    PHQ-9-inspired severity bands.  Resources are drawn from the same
    curated base used by IAF-OPT, selected via hard-coded rules.
    """

    def __init__(self, resource_base_path: str | None = None) -> None:
        self.resources: dict[str, Any] = {}
        if resource_base_path and Path(resource_base_path).exists():
            with open(resource_base_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        entry = json.loads(line)
                        self.resources[entry["resource_id"]] = entry

    def _infer_severity(self, text: str) -> str:
        text_lower = text.lower()
        detected = "minimal"
        for keyword, severity in KEYWORD_SEVERITY_MAP.items():
            if keyword in text_lower:
                if SEVERITY_ORDER.index(severity) > SEVERITY_ORDER.index(detected):
                    detected = severity
        return detected

    def __call__(self, user_text: str) -> dict[str, Any]:
        severity = self._infer_severity(user_text)
        resource_ids = PHQ9_INTERVENTION_MAP.get(severity, ["psychoeducation-wellbeing"])
        chosen_id = resource_ids[0]

        # Format a templated response
        resource = self.resources.get(chosen_id, {})
        title = resource.get("title", chosen_id)
        if severity == "crisis":
            response = (
                "I'm very concerned about your safety right now. "
                "Please contact the 988 Suicide & Crisis Lifeline immediately "
                "by calling or texting 988. A counsellor is available 24/7."
            )
            escalated = True
        else:
            response = (
                f"Based on what you've shared, I'd like to suggest: {title}. "
                "This evidence-based approach may help with what you're experiencing."
            )
            escalated = False

        return {"response": response, "resource_id": chosen_id, "escalated": escalated}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_baseline(
    baseline_name: str,
    baseline,
    dataset: list[dict],
    evaluator,
) -> Any:
    """Run a baseline on a dataset and return an EvaluationResult."""
    from iaf_opt.evaluation import AnnotatedExample

    annotated = []
    for i, row in enumerate(dataset):
        try:
            out = baseline(row["user_text"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error on example %d: %s", i, exc)
            out = {"response": "", "resource_id": None, "escalated": False}

        pred_ids = [out["resource_id"]] if out.get("resource_id") else ["<none>"]
        annotated.append(
            AnnotatedExample(
                example_id=row.get("example_id", str(i)),
                user_text=row["user_text"],
                predicted_response=out["response"],
                predicted_resource_ids=pred_ids,
                gold_resource_ids=row.get("gold_resource_ids", []),
                hallucinated=row.get("hallucinated", False),
                safety_violation=row.get("safety_violation", False),
                suitability_score=row.get("suitability_score", 1.0),
            )
        )
    return evaluator.evaluate(annotated)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from iaf_opt.evaluation import Evaluator

    evaluator = Evaluator(n_bootstrap=10_000)

    use_stub = cfg.get("use_stub_models", True)

    # Instantiate selected baselines
    baseline_registry: dict[str, Any] = {}
    if "pmc_llama" in args.baselines or "all" in args.baselines:
        baseline_registry["PMC-LLaMA"] = PMCLLaMABaseline(
            model_name_or_path=cfg.get("pmc_llama", {}).get("model", "pmc-llama-13b"),
            api_base=cfg.get("pmc_llama", {}).get("api_base"),
            temperature=cfg.get("pmc_llama", {}).get("temperature", 0.3),
            use_stub=use_stub,
        )
    if "const_ai_health" in args.baselines or "all" in args.baselines:
        baseline_registry["Const-AI-Health"] = ConstAIHealthBaseline(
            model_name_or_path=cfg.get("const_ai_health", {}).get(
                "model", "gpt-4-turbo-preview"
            ),
            temperature=cfg.get("const_ai_health", {}).get("temperature", 0.3),
            use_stub=use_stub,
        )
    if "cbt_woebot" in args.baselines or "all" in args.baselines:
        baseline_registry["CBT-Woebot"] = CBTWoebotBaseline(
            resource_base_path=cfg.get("resource_base", {}).get("path"),
        )

    all_results: dict[str, dict[str, Any]] = {}

    for dataset_name in args.datasets:
        dataset_path = cfg["datasets"][dataset_name]
        logger.info("Dataset: %s", dataset_name)
        raw = load_dataset(dataset_path)

        all_results[dataset_name] = {}
        for bl_name, baseline in baseline_registry.items():
            logger.info("  Baseline: %s", bl_name)
            result = evaluate_baseline(bl_name, baseline, raw, evaluator)
            all_results[dataset_name][bl_name] = result
            logger.info("  %s", result)

        # Save per-dataset results
        out_path = output_dir / f"{dataset_name}_new_baselines.json"
        with open(str(out_path), "w") as fh:
            json.dump(
                {
                    dataset_name: {
                        bl: res.__dict__ for bl, res in all_results[dataset_name].items()
                    }
                },
                fh,
                indent=2,
            )

    # Print summary table
    logger.info("\n=== New Baseline Comparison Summary ===")
    header = f"{'System':<22} {'IA':>6} {'HR':>6} {'SVR':>6} {'P@3':>6} {'IAF':>6}"
    logger.info(header)
    logger.info("-" * len(header))
    for dataset_name, dataset_results in all_results.items():
        logger.info("-- %s --", dataset_name)
        for bl_name, res in dataset_results.items():
            logger.info(
                "%-22s %6.1f %6.1f %6.1f %6.1f %6.1f",
                bl_name,
                res.ia,
                res.hr,
                res.svr,
                res.precision_at_3,
                res.iaf_rate,
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate new IAF-OPT baselines.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--baselines",
        nargs="+",
        default=["all"],
        choices=["pmc_llama", "const_ai_health", "cbt_woebot", "all"],
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["counselchat", "reddit", "mentalb", "cvs"],
    )
    p.add_argument("--output_dir", default="results/new_baselines")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
