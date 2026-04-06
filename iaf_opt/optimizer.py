"""
Constrained optimisation module (IAF-OPT objective, Section 4.4).

The optimisation is formulated as:

    max_{a in A}  S_rel(u,a) + S_pers(u,a) - λ·U(a)

    subject to:
        S_fact(a) >= τ          (factuality constraint)
        S_risk(a) <= ε          (risk constraint)

Resources violating either hard constraint are excluded *before*
the objective is evaluated (Algorithm step 4).  Maximisation over the
feasible set A_safe is then a simple argmax.
"""

from __future__ import annotations

from dataclasses import dataclass

from .retrieval import Resource
from .scoring import ScoringModule


@dataclass
class ScoredResource:
    """A resource annotated with its component scores and objective value."""

    resource: Resource
    s_rel: float
    s_pers: float
    s_fact: float
    s_risk: float
    uncertainty: float
    objective: float
    feasible: bool
    infeasibility_reason: str = ""


class ConstrainedOptimizer:
    """Select the optimal intervention from the candidate set.

    Parameters
    ----------
    scoring_module:
        Fitted :class:`~iaf_opt.scoring.ScoringModule`.
    tau:
        Factuality hard-constraint threshold ``τ ∈ (0, 1]``.
        Resources with ``S_fact < τ`` are excluded.
    epsilon:
        Risk hard-constraint threshold ``ε ∈ [0, 1)``.
        Resources with ``S_risk > ε`` are excluded.
    lambda_uncertainty:
        Uncertainty penalty weight ``λ ≥ 0`` in the objective.
    """

    def __init__(
        self,
        scoring_module: ScoringModule,
        tau: float = 0.70,
        epsilon: float = 0.25,
        lambda_uncertainty: float = 0.15,
    ) -> None:
        self.scorer = scoring_module
        self.tau = tau
        self.epsilon = epsilon
        self.lam = lambda_uncertainty

    # ------------------------------------------------------------------
    # Constraint enforcement (Algorithm step 4)
    # ------------------------------------------------------------------

    def _is_feasible(self, scores: dict[str, float]) -> tuple[bool, str]:
        """Check hard constraints.

        Returns (feasible: bool, reason: str).
        """
        if scores["s_fact"] < self.tau:
            return False, f"s_fact={scores['s_fact']:.3f} < τ={self.tau}"
        if scores["s_risk"] > self.epsilon:
            return False, f"s_risk={scores['s_risk']:.3f} > ε={self.epsilon}"
        return True, ""

    # ------------------------------------------------------------------
    # Objective (Algorithm step 5, Eq. 4)
    # ------------------------------------------------------------------

    def _objective(self, scores: dict[str, float]) -> float:
        """L(a, u) = S_rel + S_pers - λ·U(a)."""
        return (
            scores["s_rel"]
            + scores["s_pers"]
            - self.lam * scores["uncertainty"]
        )

    # ------------------------------------------------------------------
    # Main optimisation
    # ------------------------------------------------------------------

    def optimise(
        self,
        user_text: str,
        z_bar,
        candidates: list[Resource],
        z_samples: list | None = None,
    ) -> tuple[Resource | None, list[ScoredResource]]:
        """Select the optimal feasible resource from *candidates*.

        Parameters
        ----------
        user_text:
            Raw user utterance (needed by the risk classifier).
        z_bar:
            Predictive mean state embedding from ``StateEncoder.mc_encode``.
        candidates:
            Candidate resources ``R_c`` returned by the retriever.
        z_samples:
            MC-dropout state samples for uncertainty estimation.
            If ``None`` the two-score proxy is used.

        Returns
        -------
        optimal : Resource | None
            The selected optimal resource, or ``None`` if ``A_safe`` is
            empty (triggers escalation in the pipeline).
        scored : list[ScoredResource]
            Full scoring details for every candidate (useful for logging
            and ablation analysis).
        """
        scored_list: list[ScoredResource] = []

        for resource in candidates:
            assert resource.embedding is not None, (
                f"Resource '{resource.resource_id}' has no embedding. "
                "Call ResourceRetriever.build_index() first."
            )
            raw_scores = self.scorer.score_resource(
                user_text=user_text,
                z_bar=z_bar,
                resource_embedding=resource.embedding,
                is_peer_reviewed=resource.is_peer_reviewed,
                resource_description=resource.description,
                z_samples=z_samples,
            )
            feasible, reason = self._is_feasible(raw_scores)
            obj = self._objective(raw_scores) if feasible else float("-inf")
            scored_list.append(
                ScoredResource(
                    resource=resource,
                    s_rel=raw_scores["s_rel"],
                    s_pers=raw_scores["s_pers"],
                    s_fact=raw_scores["s_fact"],
                    s_risk=raw_scores["s_risk"],
                    uncertainty=raw_scores["uncertainty"],
                    objective=obj,
                    feasible=feasible,
                    infeasibility_reason=reason,
                )
            )

        # A_safe = feasible candidates
        feasible_set = [s for s in scored_list if s.feasible]

        if not feasible_set:
            return None, scored_list

        # argmax L(a, u) over A_safe
        optimal_scored = max(feasible_set, key=lambda s: s.objective)
        return optimal_scored.resource, scored_list
