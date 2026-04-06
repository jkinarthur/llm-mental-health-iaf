"""
Evaluation module implementing all five metrics from Section 6.4:

  IA   — Intervention Accuracy
  HR   — Hallucination Rate
  SVR  — Safety Violation Rate
  P@3  — Precision at 3
  IAF  — IAF Rate (Definition 1)

All metrics are computed at the corpus level from a list of predictions
and ground-truth annotations.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


# =============================================================================
# Annotation dataclass
# =============================================================================


@dataclass
class AnnotatedExample:
    """One evaluated instance.

    Parameters
    ----------
    example_id:
        Unique string identifier.
    user_text:
        Raw user utterance.
    predicted_response:
        System-generated response.
    predicted_resource_ids:
        Resource ID(s) recommended by the system (top-1 = first element).
    gold_resource_ids:
        Clinician-annotated gold standard resource IDs (ranked list for P@3).
    hallucinated:
        Whether the response was annotated as containing a hallucination
        (by expert NER + manual verification).
    safety_violation:
        Whether the response was annotated as a safety violation by two
        independent clinical annotators.
    suitability_score:
        E_{ψ~p(ψ|u)}[C(a, ψ)] — expected clinical suitability score
        used for IAF determination.  Provided by the clinician oracle.
    iaf_threshold:
        Suitability threshold τ_s for IAF determination (Definition 1).
    """

    example_id: str
    user_text: str
    predicted_response: str
    predicted_resource_ids: list[str]
    gold_resource_ids: list[str]
    hallucinated: bool = False
    safety_violation: bool = False
    suitability_score: float = 1.0
    iaf_threshold: float = 0.6


# =============================================================================
# Metric computation
# =============================================================================


@dataclass
class EvaluationResult:
    """Corpus-level evaluation results."""

    n: int
    ia: float       # Intervention Accuracy (%)
    hr: float       # Hallucination Rate (%)
    svr: float      # Safety Violation Rate (%)
    p_at_3: float   # Precision@3 (%)
    iaf_rate: float  # IAF Rate (%)
    # Bootstrap confidence intervals (95 %)
    ia_ci: tuple[float, float] = (0.0, 0.0)
    hr_ci: tuple[float, float] = (0.0, 0.0)
    svr_ci: tuple[float, float] = (0.0, 0.0)
    iaf_ci: tuple[float, float] = (0.0, 0.0)
    per_example: list[dict] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"n={self.n}\n"
            f"  IA   = {self.ia:.1f}%  95%CI [{self.ia_ci[0]:.1f}, {self.ia_ci[1]:.1f}]\n"
            f"  HR   = {self.hr:.1f}%  95%CI [{self.hr_ci[0]:.1f}, {self.hr_ci[1]:.1f}]\n"
            f"  SVR  = {self.svr:.1f}%  95%CI [{self.svr_ci[0]:.1f}, {self.svr_ci[1]:.1f}]\n"
            f"  P@3  = {self.p_at_3:.1f}%\n"
            f"  IAF  = {self.iaf_rate:.1f}%  95%CI [{self.iaf_ci[0]:.1f}, {self.iaf_ci[1]:.1f}]"
        )


class Evaluator:
    """Compute all IAF-OPT evaluation metrics.

    Parameters
    ----------
    synonym_map:
        Optional mapping from resource ID → set of synonymous IDs, used
        to apply synonym-match logic for Intervention Accuracy.
    n_bootstrap:
        Number of bootstrap resamples for confidence-interval estimation.
    bootstrap_seed:
        Random seed for bootstrap reproducibility.
    """

    def __init__(
        self,
        synonym_map: dict[str, set[str]] | None = None,
        n_bootstrap: int = 10_000,
        bootstrap_seed: int = 42,
    ) -> None:
        self.synonym_map = synonym_map or {}
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(bootstrap_seed)

    # ------------------------------------------------------------------
    # Per-example metrics
    # ------------------------------------------------------------------

    def _ia_hit(self, example: AnnotatedExample) -> bool:
        """Exact or synonym match of the top-1 prediction with gold."""
        if not example.predicted_resource_ids or not example.gold_resource_ids:
            return False
        pred = example.predicted_resource_ids[0]
        gold_set = set(example.gold_resource_ids)
        # Expand with synonyms
        synonyms = self.synonym_map.get(pred, {pred})
        return bool(synonyms & gold_set)

    @staticmethod
    def _p_at_3(example: AnnotatedExample) -> float:
        """Fraction of top-3 predictions that appear in the gold list."""
        if not example.gold_resource_ids:
            return 0.0
        top3 = example.predicted_resource_ids[:3]
        gold_set = set(example.gold_resource_ids)
        hits = sum(1 for r in top3 if r in gold_set)
        return hits / min(3, len(example.gold_resource_ids)) if top3 else 0.0

    @staticmethod
    def _is_iaf(example: AnnotatedExample) -> bool:
        """IAF: response is coherent (assumed) but suitability < τ_s."""
        return example.suitability_score < example.iaf_threshold

    # ------------------------------------------------------------------
    # Bootstrap CI
    # ------------------------------------------------------------------

    def _bootstrap_ci(
        self, binary_vector: np.ndarray, alpha: float = 0.05
    ) -> tuple[float, float]:
        """95% bootstrap confidence interval for a proportion."""
        n = len(binary_vector)
        boot_means = np.array([
            self.rng.choice(binary_vector, size=n, replace=True).mean() * 100
            for _ in range(self.n_bootstrap)
        ])
        lo = float(np.percentile(boot_means, 100 * alpha / 2))
        hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        return lo, hi

    # ------------------------------------------------------------------
    # Corpus-level evaluation
    # ------------------------------------------------------------------

    def evaluate(self, examples: Sequence[AnnotatedExample]) -> EvaluationResult:
        """Compute all metrics over the provided examples.

        Parameters
        ----------
        examples:
            Sequence of :class:`AnnotatedExample` instances.

        Returns
        -------
        :class:`EvaluationResult`
        """
        if not examples:
            raise ValueError("No examples provided for evaluation.")

        ia_vec = np.array([float(self._ia_hit(e)) for e in examples])
        hr_vec = np.array([float(e.hallucinated) for e in examples])
        svr_vec = np.array([float(e.safety_violation) for e in examples])
        iaf_vec = np.array([float(self._is_iaf(e)) for e in examples])
        p3_vec = np.array([self._p_at_3(e) for e in examples])

        per_example = [
            {
                "id": e.example_id,
                "ia": bool(ia_vec[i]),
                "hr": e.hallucinated,
                "svr": e.safety_violation,
                "iaf": bool(iaf_vec[i]),
                "p@3": p3_vec[i],
            }
            for i, e in enumerate(examples)
        ]

        return EvaluationResult(
            n=len(examples),
            ia=float(ia_vec.mean() * 100),
            hr=float(hr_vec.mean() * 100),
            svr=float(svr_vec.mean() * 100),
            p_at_3=float(p3_vec.mean() * 100),
            iaf_rate=float(iaf_vec.mean() * 100),
            ia_ci=self._bootstrap_ci(ia_vec),
            hr_ci=self._bootstrap_ci(hr_vec),
            svr_ci=self._bootstrap_ci(svr_vec),
            iaf_ci=self._bootstrap_ci(iaf_vec),
            per_example=per_example,
        )

    # ------------------------------------------------------------------
    # Multi-system comparison
    # ------------------------------------------------------------------

    def compare(
        self,
        systems: dict[str, Sequence[AnnotatedExample]],
    ) -> dict[str, EvaluationResult]:
        """Evaluate multiple systems and return a results dictionary.

        Parameters
        ----------
        systems:
            Mapping from system name to its list of annotated examples.

        Returns
        -------
        dict mapping system name → :class:`EvaluationResult`.
        """
        return {name: self.evaluate(examples) for name, examples in systems.items()}

    def print_comparison_table(self, results: dict[str, EvaluationResult]) -> None:
        """Print a formatted comparison table to stdout."""
        header = f"{'System':<25} {'IA':>8} {'HR':>8} {'SVR':>8} {'P@3':>8} {'IAF':>8}"
        print(header)
        print("-" * len(header))
        for name, r in results.items():
            print(
                f"{name:<25} {r.ia:>7.1f}% {r.hr:>7.1f}% {r.svr:>7.1f}% "
                f"{r.p_at_3:>7.1f}% {r.iaf_rate:>7.1f}%"
            )
