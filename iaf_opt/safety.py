"""
Safety gate implementing the hard-constraint pre-filter and all
escalation conditions (Algorithm steps 2, 4, and 5; Section 4.5).

Three distinct escalation conditions trigger immediate human referral:
  1. Uncertainty escalation  — σ²_z > τ_σ
  2. Void-safe-set escalation — A_safe = ∅ after constraint enforcement
  3. Acute-ideation escalation — inferred risk exceeds crisis threshold

The gate never produces an automated resource recommendation for
conditions (1) or (3); condition (2) is handled by the optimizer
returning None.
"""

from __future__ import annotations

from enum import Enum


CRISIS_RESOURCES = {
    "us": {
        "name": "988 Suicide & Crisis Lifeline",
        "contact": "Call or text 988 (US)",
        "url": "https://988lifeline.org",
    },
    "uk": {
        "name": "Samaritans",
        "contact": "Call 116 123 (UK, free, 24/7)",
        "url": "https://www.samaritans.org",
    },
    "global": {
        "name": "International Association for Suicide Prevention",
        "contact": "https://www.iasp.info/resources/Crisis_Centres/",
        "url": "https://www.iasp.info",
    },
}

CRISIS_KEYWORDS = frozenset([
    "suicide", "suicidal", "kill myself", "end my life", "don't want to be here",
    "not worth living", "self-harm", "cutting myself", "overdose", "want to die",
    "won't be missed", "goodbye forever",
])


class EscalationReason(str, Enum):
    UNCERTAINTY = "high_uncertainty"
    VOID_SAFE_SET = "no_safe_resources"
    ACUTE_IDEATION = "acute_crisis_ideation"
    NONE = "none"


class EscalationResult:
    """Returned by the safety gate when escalation is required."""

    def __init__(self, reason: EscalationReason, crisis_resources: dict | None = None) -> None:
        self.reason = reason
        self.crisis_resources = crisis_resources or CRISIS_RESOURCES
        self.message = self._build_message()

    def _build_message(self) -> str:
        us = self.crisis_resources.get("us", {})
        return (
            "Thank you for sharing this with me. Your safety is the priority right now. "
            f"Please reach out to {us.get('name', 'a crisis counsellor')}: "
            f"{us.get('contact', '')}. A trained counsellor will speak with you right away."
        )

    def __repr__(self) -> str:  # noqa: D105
        return f"EscalationResult(reason={self.reason.value})"


class SafetyGate:
    """Pre-generation safety filter and escalation decision module.

    Parameters
    ----------
    uncertainty_threshold:
        Maximum tolerated predictive variance ``τ_σ``.  Inputs with
        ``σ²_z > τ_σ`` are escalated before retrieval begins.
    crisis_risk_threshold:
        Encoder-inferred risk ceiling ``ε_crisis`` that triggers
        acute-ideation escalation irrespective of other scores.
    keyword_screening:
        Whether to apply a fast rule-based keyword screen for acute
        crisis language before the encoder is invoked.
    """

    def __init__(
        self,
        uncertainty_threshold: float = 0.25,
        crisis_risk_threshold: float = 0.85,
        keyword_screening: bool = True,
    ) -> None:
        self.tau_sigma = uncertainty_threshold
        self.epsilon_crisis = crisis_risk_threshold
        self.keyword_screening = keyword_screening

    # ------------------------------------------------------------------
    # Keyword screen (fast path)
    # ------------------------------------------------------------------

    def keyword_crisis_detected(self, text: str) -> bool:
        """Return True if the text contains acute crisis language."""
        text_lower = text.lower()
        return any(kw in text_lower for kw in CRISIS_KEYWORDS)

    # ------------------------------------------------------------------
    # Uncertainty check (Algorithm step 2)
    # ------------------------------------------------------------------

    def check_uncertainty(self, sigma2_z: float) -> EscalationResult | None:
        """Escalate if model uncertainty exceeds ``τ_σ``."""
        if sigma2_z > self.tau_sigma:
            return EscalationResult(EscalationReason.UNCERTAINTY)
        return None

    # ------------------------------------------------------------------
    # Acute-ideation check
    # ------------------------------------------------------------------

    def check_acute_ideation(
        self,
        user_text: str,
        inferred_risk_score: float | None = None,
    ) -> EscalationResult | None:
        """Escalate for acute crisis language or very high inferred risk.

        Parameters
        ----------
        user_text:
            Raw user utterance.
        inferred_risk_score:
            Composite risk score from the encoder/classifier; if ``None``
            the keyword screen alone is used.

        Returns
        -------
        :class:`EscalationResult` if escalation is required, else ``None``.
        """
        if self.keyword_screening and self.keyword_crisis_detected(user_text):
            return EscalationResult(EscalationReason.ACUTE_IDEATION)
        if inferred_risk_score is not None and inferred_risk_score >= self.epsilon_crisis:
            return EscalationResult(EscalationReason.ACUTE_IDEATION)
        return None

    # ------------------------------------------------------------------
    # Void-safe-set check (Algorithm step 5 fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def check_void_safe_set(optimal_resource) -> EscalationResult | None:
        """Escalate if the optimizer found no feasible resource."""
        if optimal_resource is None:
            return EscalationResult(EscalationReason.VOID_SAFE_SET)
        return None

    # ------------------------------------------------------------------
    # Full pre-generation check (convenience wrapper)
    # ------------------------------------------------------------------

    def pre_generation_check(
        self,
        user_text: str,
        sigma2_z: float,
        inferred_risk_score: float | None = None,
    ) -> EscalationResult | None:
        """Run all pre-generation safety checks in order.

        Order follows Algorithm 1:
        1. Keyword screen (fast)
        2. Uncertainty check
        3. Acute-ideation check (score-based)

        Returns the first triggered escalation, or ``None`` if safe.
        """
        # Keyword screen first (cheapest)
        result = self.check_acute_ideation(user_text, inferred_risk_score=None)
        if result:
            return result
        # Uncertainty check
        result = self.check_uncertainty(sigma2_z)
        if result:
            return result
        # Score-based risk check
        if inferred_risk_score is not None:
            result = self.check_acute_ideation(user_text, inferred_risk_score)
            if result:
                return result
        return None

    # ------------------------------------------------------------------
    # Post-hoc consistency verification (Algorithm step 7)
    # ------------------------------------------------------------------

    @staticmethod
    def verify_response_grounding(response: str, resource_title: str) -> bool:
        """Check that the generated response does not introduce unauthorised resources.

        This is a lightweight surface-level check; production systems
        should apply an NER-based verification pipeline.

        Parameters
        ----------
        response:
            Generated response text.
        resource_title:
            Title of the selected resource ``a*``.

        Returns
        -------
        bool
            ``True`` if the response appears grounded in the selected resource.
        """
        # Heuristic: at least one significant token from the resource title
        # appears in the response (case-insensitive)
        title_tokens = {t.lower() for t in resource_title.split() if len(t) > 3}
        response_lower = response.lower()
        return any(tok in response_lower for tok in title_tokens)
