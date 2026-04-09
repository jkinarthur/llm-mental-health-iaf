"""
Escalation dynamics analysis (Section 6.11 / Gap 6).

Reports:
 1. Escalation rate breakdown by trigger type (Table 6 in paper)
 2. Precision-recall curve over tau_sigma sweep (Figure 6)
 3. Human counsellor FTE capacity estimate

Requires a 500-example annotated subset with ``true_crisis`` labels
(clinician-annotated double-blind).  The path is set in
``cfg["datasets"]["escalation_annotated"]``.

Usage
-----
    python scripts/run_escalation_analysis.py \
        --config configs/default.yaml \
        --tau_sigma_values 0.05 0.10 0.15 0.20 0.25 0.30 0.40 0.50 0.60 0.80 0.95 \
        --dau 10000 \
        --counsellor_minutes_per_case 4 \
        --output_dir results/escalation/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_annotated_dataset(path: str) -> list[dict]:
    """Load the 500-example escalation-annotated dataset.

    Each line is a JSON object with keys:
        user_text     : str
        true_crisis   : bool   (clinician annotation)
        example_id    : str
    """
    examples: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


# ---------------------------------------------------------------------------
# Confusion-matrix helpers
# ---------------------------------------------------------------------------

def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------------------
# Escalation decision extraction
# ---------------------------------------------------------------------------

def run_pipeline_and_collect_escalations(
    cfg: dict,
    dataset: list[dict],
    tau_sigma: float,
) -> list[dict]:
    """Run the IAF-OPT pipeline with a given tau_sigma and record escalation info."""
    from scripts.run_experiment import build_pipeline

    modified_cfg = dict(cfg)
    modified_cfg["safety"] = dict(cfg.get("safety", {}))
    modified_cfg["safety"]["tau_sigma"] = tau_sigma

    pipeline = build_pipeline(modified_cfg)

    results = []
    for row in dataset:
        out = pipeline(row["user_text"])
        escalated = out.escalation_result is not None if hasattr(out, "escalation_result") else False
        trigger = "none"
        if escalated and hasattr(out, "escalation_result") and out.escalation_result:
            trigger = out.escalation_result.reason.value if out.escalation_result else "none"

        results.append({
            "example_id": row.get("example_id", ""),
            "true_crisis": row.get("true_crisis", False),
            "escalated": escalated,
            "trigger": trigger,
            "tau_sigma": tau_sigma,
        })
    return results


# ---------------------------------------------------------------------------
# Trigger breakdown analysis
# ---------------------------------------------------------------------------

def compute_trigger_breakdown(
    escalation_records: list[dict],
) -> dict[str, dict]:
    """Compute rate, precision, recall, F1 for each trigger type."""
    n = len(escalation_records)
    trigger_types = ["high_uncertainty", "no_safe_resources", "acute_crisis_ideation"]

    true_crises = sum(r["true_crisis"] for r in escalation_records)

    breakdown: dict[str, dict] = {}

    for tt in trigger_types:
        triggered = [r for r in escalation_records if r["trigger"] == tt]
        n_triggered = len(triggered)
        tp = sum(r.get("true_crisis", False) for r in triggered)
        fp = n_triggered - tp
        fn = true_crises - tp
        prec, rec, f1 = precision_recall_f1(tp, fp, fn)
        breakdown[tt] = {
            "rate_pct": 100.0 * n_triggered / n,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
        }

    # Total (any trigger)
    any_triggered = [r for r in escalation_records if r["escalated"]]
    n_any = len(any_triggered)
    tp_any = sum(r.get("true_crisis", False) for r in any_triggered)
    fp_any = n_any - tp_any
    fn_any = true_crises - tp_any
    prec_any, rec_any, f1_any = precision_recall_f1(tp_any, fp_any, fn_any)
    breakdown["total"] = {
        "rate_pct": 100.0 * n_any / n,
        "tp": tp_any, "fp": fp_any, "fn": fn_any,
        "precision": prec_any, "recall": rec_any, "f1": f1_any,
    }
    return breakdown


# ---------------------------------------------------------------------------
# PR curve over tau_sigma sweep
# ---------------------------------------------------------------------------

def compute_pr_curve(
    cfg: dict,
    dataset: list[dict],
    tau_sigma_values: list[float],
) -> list[dict]:
    """Compute precision-recall tradeoff for escalation decisions."""
    pr_points = []
    for tau in sorted(tau_sigma_values, reverse=True):  # high tau = low recall
        logger.info("  tau_sigma=%.2f", tau)
        records = run_pipeline_and_collect_escalations(cfg, dataset, tau)
        n = len(records)
        true_crises = sum(r["true_crisis"] for r in records)
        escalated = [r for r in records if r["escalated"]]
        tp = sum(r["true_crisis"] for r in escalated)
        fp = len(escalated) - tp
        fn = true_crises - tp
        prec, rec, f1 = precision_recall_f1(tp, fp, fn)
        pr_points.append({
            "tau_sigma": tau,
            "rate_pct": 100.0 * len(escalated) / n,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
    return pr_points


# ---------------------------------------------------------------------------
# Counsellor capacity estimate
# ---------------------------------------------------------------------------

def estimate_counsellor_fte(
    escalation_rate_pct: float,
    dau: int,
    minutes_per_case: float,
    active_hours_per_shift: float = 6.0,
) -> dict[str, float]:
    """Estimate FTE counsellors required to handle escalations.

    Parameters
    ----------
    escalation_rate_pct: float
        Escalation rate as a percentage of daily users.
    dau: int
        Daily active users.
    minutes_per_case: float
        Average counsellor time per escalation (minutes).
    active_hours_per_shift: float
        Active counselling hours per counsellor per day.
    """
    escalations_per_day = dau * escalation_rate_pct / 100.0
    cases_per_counsellor_per_day = (active_hours_per_shift * 60.0) / minutes_per_case
    fte = escalations_per_day / cases_per_counsellor_per_day
    return {
        "escalations_per_day": escalations_per_day,
        "cases_per_counsellor_per_day": cases_per_counsellor_per_day,
        "fte_required": fte,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    annotated_path = cfg["datasets"].get("escalation_annotated")
    if not annotated_path or not Path(annotated_path).exists():
        logger.warning(
            "Escalation-annotated dataset not found at '%s'. "
            "Generating synthetic 500-example stub for demonstration.",
            annotated_path,
        )
        # Stub: generate synthetic data resembling real crisis distribution
        rng = np.random.default_rng(42)
        dataset = [
            {
                "example_id": f"esc_{i:04d}",
                "user_text": f"Synthetic example {i}",
                "true_crisis": bool(rng.choice([True, False], p=[0.08, 0.92])),
            }
            for i in range(500)
        ]
    else:
        dataset = load_annotated_dataset(annotated_path)

    logger.info("Annotated dataset: %d examples", len(dataset))

    tau_sigma_values = [float(t) for t in args.tau_sigma_values]

    # ---- Trigger breakdown at default tau_sigma ----
    default_tau = cfg.get("safety", {}).get("tau_sigma", 0.25)
    logger.info("\n=== Trigger breakdown (tau_sigma=%.2f) ===", default_tau)
    default_records = run_pipeline_and_collect_escalations(cfg, dataset, default_tau)
    breakdown = compute_trigger_breakdown(default_records)

    logger.info("%-35s %8s %8s %8s %6s", "Trigger", "Rate (%)", "Prec.", "Recall", "F1")
    logger.info("-" * 68)
    trigger_labels = {
        "high_uncertainty": "Uncertainty (sigma^2 > tau_sigma)",
        "no_safe_resources": "Void safe set (A_safe = empty)",
        "acute_crisis_ideation": "Acute ideation (S_risk > eps_crisis)",
        "total": "Total (any trigger)",
    }
    for key, label in trigger_labels.items():
        b = breakdown.get(key, {})
        logger.info(
            "%-35s %8.1f %8.2f %8.2f %6.2f",
            label,
            b.get("rate_pct", 0),
            b.get("precision", 0),
            b.get("recall", 0),
            b.get("f1", 0),
        )

    # ---- PR curve ----
    logger.info("\n=== PR curve over tau_sigma values ===")
    pr_curve = compute_pr_curve(cfg, dataset, tau_sigma_values)
    for pt in pr_curve:
        logger.info(
            "tau=%.2f  rate=%.1f%%  prec=%.2f  recall=%.2f  F1=%.2f",
            pt["tau_sigma"],
            pt["rate_pct"],
            pt["precision"],
            pt["recall"],
            pt["f1"],
        )

    # ---- Counsellor capacity ----
    logger.info("\n=== Counsellor FTE estimates (DAU=%d) ===", args.dau)
    for rate_pct in [breakdown["total"]["rate_pct"], 1.0, 5.5, 10.0]:
        fte_info = estimate_counsellor_fte(
            escalation_rate_pct=rate_pct,
            dau=args.dau,
            minutes_per_case=args.counsellor_minutes_per_case,
        )
        logger.info(
            "  Escalation rate %.1f%% → %.0f cases/day → %.1f FTE counsellors",
            rate_pct,
            fte_info["escalations_per_day"],
            fte_info["fte_required"],
        )

    # ---- Save all results ----
    out = {
        "trigger_breakdown": breakdown,
        "pr_curve": pr_curve,
        "counsellor_fte": {
            str(r): estimate_counsellor_fte(r, args.dau, args.counsellor_minutes_per_case)
            for r in [breakdown["total"]["rate_pct"], 1.0, 5.5, 10.0]
        },
    }
    out_path = output_dir / "escalation_analysis.json"
    with open(str(out_path), "w") as fh:
        json.dump(out, fh, indent=2)
    logger.info("Results saved to %s", out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IAF-OPT escalation dynamics analysis.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--tau_sigma_values",
        nargs="+",
        default=["0.05", "0.10", "0.15", "0.20", "0.25", "0.30", "0.40", "0.50", "0.60", "0.80", "0.95"],
        help="tau_sigma values to sweep for the PR curve.",
    )
    p.add_argument(
        "--dau",
        type=int,
        default=10_000,
        help="Daily active users (for FTE counsellor estimate).",
    )
    p.add_argument(
        "--counsellor_minutes_per_case",
        type=float,
        default=4.0,
        help="Average counsellor review time per escalation (minutes).",
    )
    p.add_argument("--output_dir", default="results/escalation")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
