"""
End-to-end IAF-OPT pipeline (Algorithm 1, Section 4).

Orchestrates all components:
  StateEncoder → SafetyGate → ResourceRetriever → ConstrainedOptimizer → LLM

The pipeline implements the full 7-step algorithm:
  1. MC-dropout state inference
  2. Uncertainty thresholding (abstention)
  3. Candidate retrieval
  4. Hard constraint enforcement
  5. Uncertainty-penalised objective maximisation
  6. Grounded response generation
  7. Post-hoc consistency verification
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .encoder import StateEncoder
from .optimizer import ConstrainedOptimizer, ScoredResource
from .retrieval import Resource, ResourceRetriever
from .safety import EscalationResult, SafetyGate

logger = logging.getLogger(__name__)


# =============================================================================
# Pipeline output
# =============================================================================


@dataclass
class PipelineResult:
    """Complete result of one IAF-OPT inference call.

    Attributes
    ----------
    response:
        The final generated response (or the escalation message).
    escalated:
        Whether the system escalated to a human counsellor.
    escalation_result:
        Details of the escalation if applicable.
    optimal_resource:
        The selected resource ``a*`` (``None`` if escalated).
    scored_candidates:
        Scoring details for all candidates (empty if escalated early).
    sigma2_z:
        Predictive variance of the state encoder.
    grounding_verified:
        Whether post-hoc consistency verification passed.
    audit_log:
        Free-form diagnostic information for clinical audit.
    """

    response: str
    escalated: bool
    escalation_result: EscalationResult | None = None
    optimal_resource: Resource | None = None
    scored_candidates: list[ScoredResource] = field(default_factory=list)
    sigma2_z: float = 0.0
    grounding_verified: bool = True
    audit_log: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Pipeline
# =============================================================================


class IAFOptPipeline:
    """Full IAF-OPT inference pipeline.

    Parameters
    ----------
    encoder:
        Fitted :class:`~iaf_opt.encoder.StateEncoder`.
    retriever:
        :class:`~iaf_opt.retrieval.ResourceRetriever` with a built index.
    optimizer:
        :class:`~iaf_opt.optimizer.ConstrainedOptimizer`.
    safety_gate:
        :class:`~iaf_opt.safety.SafetyGate`.
    llm_client:
        Object with a ``generate(prompt: str) -> str`` method.
        Wrap any LLM SDK (OpenAI, HuggingFace, etc.) behind this interface.
    mc_samples:
        Number of MC-dropout samples ``K``.
    device:
        Torch device string.
    """

    def __init__(
        self,
        encoder: StateEncoder,
        retriever: ResourceRetriever,
        optimizer: ConstrainedOptimizer,
        safety_gate: SafetyGate,
        llm_client: Any,
        mc_samples: int = 20,
        device: str = "cpu",
    ) -> None:
        self.encoder = encoder.to(device).eval()
        self.retriever = retriever
        self.optimizer = optimizer
        self.safety_gate = safety_gate
        self.llm = llm_client
        self.K = mc_samples
        self.device = device

    # ------------------------------------------------------------------
    # Prompt template
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(user_text: str, resource: Resource) -> str:
        """Construct the grounded generation prompt (Section 4.6)."""
        return (
            "You are a compassionate, evidence-based mental health support assistant.\n\n"
            "The user has shared the following:\n"
            f'"""\n{user_text}\n"""\n\n'
            "Based on the following clinically validated resource ONLY, "
            "provide a supportive, grounded response. "
            "Do NOT recommend any resources, medications, or strategies "
            "not described below.\n\n"
            f"Resource: {resource.title}\n"
            f"{resource.description}\n\n"
            "Response:"
        )

    # ------------------------------------------------------------------
    # Main inference (Algorithm 1)
    # ------------------------------------------------------------------

    def __call__(self, user_text: str) -> PipelineResult:
        """Run IAF-OPT for one user utterance.

        Parameters
        ----------
        user_text:
            The raw user message.

        Returns
        -------
        :class:`PipelineResult`
        """
        audit: dict[str, Any] = {"user_text_length": len(user_text)}

        # ── Step 1: MC-dropout state inference ──────────────────────────
        z_bar, sigma2_z = self.encoder.mc_encode(user_text, k=self.K, device=self.device)
        audit["sigma2_z"] = sigma2_z
        logger.debug("State encoded. σ²_z=%.4f", sigma2_z)

        # ── Step 2: Uncertainty / acute-ideation check ──────────────────
        escalation = self.safety_gate.pre_generation_check(
            user_text=user_text,
            sigma2_z=sigma2_z,
        )
        if escalation is not None:
            audit["escalation_reason"] = escalation.reason.value
            logger.info("Escalation triggered: %s", escalation.reason.value)
            return PipelineResult(
                response=escalation.message,
                escalated=True,
                escalation_result=escalation,
                sigma2_z=sigma2_z,
                audit_log=audit,
            )

        # ── Step 3: Candidate retrieval ─────────────────────────────────
        candidates = self.retriever.retrieve(z_bar)
        audit["n_candidates"] = len(candidates)
        logger.debug("Retrieved %d candidates.", len(candidates))

        if not candidates:
            from .safety import EscalationReason
            esc = EscalationResult(EscalationReason.VOID_SAFE_SET)
            audit["escalation_reason"] = esc.reason.value
            return PipelineResult(
                response=esc.message,
                escalated=True,
                escalation_result=esc,
                sigma2_z=sigma2_z,
                audit_log=audit,
            )

        # ── Steps 4–5: Constraint enforcement + objective maximisation ──
        # Get the full set of MC samples for accurate uncertainty estimation
        z_bar_np = z_bar.cpu().numpy() if hasattr(z_bar, "cpu") else z_bar
        optimal_resource, scored_candidates = self.optimizer.optimise(
            user_text=user_text,
            z_bar=z_bar_np,
            candidates=candidates,
        )
        audit["n_feasible"] = sum(1 for s in scored_candidates if s.feasible)
        audit["n_infeasible"] = sum(1 for s in scored_candidates if not s.feasible)

        # ── Void-safe-set check ─────────────────────────────────────────
        escalation = SafetyGate.check_void_safe_set(optimal_resource)
        if escalation is not None:
            audit["escalation_reason"] = escalation.reason.value
            logger.info("No feasible resources; escalating.")
            return PipelineResult(
                response=escalation.message,
                escalated=True,
                escalation_result=escalation,
                scored_candidates=scored_candidates,
                sigma2_z=sigma2_z,
                audit_log=audit,
            )

        audit["selected_resource_id"] = optimal_resource.resource_id
        logger.info("Selected resource: %s", optimal_resource.title)

        # ── Step 6: Grounded response generation ────────────────────────
        prompt = self._build_prompt(user_text, optimal_resource)
        response = self.llm.generate(prompt)

        # ── Step 7: Post-hoc consistency verification ────────────────────
        grounding_ok = SafetyGate.verify_response_grounding(response, optimal_resource.title)
        if not grounding_ok:
            logger.warning(
                "Post-hoc grounding check FAILED for resource '%s'. "
                "Flagging for clinical audit.",
                optimal_resource.title,
            )
        audit["grounding_verified"] = grounding_ok

        return PipelineResult(
            response=response,
            escalated=False,
            optimal_resource=optimal_resource,
            scored_candidates=scored_candidates,
            sigma2_z=sigma2_z,
            grounding_verified=grounding_ok,
            audit_log=audit,
        )
