"""
Scoring module implementing the four component scores used in IAF-OPT:

  S_rel  — Relevance score (cosine similarity, Section 4.3)
  S_pers — Personalisation score (learned compatibility, Section 4.3)
  S_fact — Factual grounding score (binary provenance, Section 4.3)
  S_risk — Risk penalty (classifier, Section 4.3)

And the uncertainty term U(a) (Section 4.4, Eq. 3) used to penalise
resources whose score estimates have high variance across MC-dropout
samples.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# Personalisation network  φ_ω
# =============================================================================


class PersonalisationNet(nn.Module):
    """Two-layer MLP that predicts compatibility between state and resource.

    Parameters
    ----------
    state_dim:
        Dimension of the state embedding ``z`` (output of StateEncoder).
    resource_dim:
        Dimension of the resource embedding ``e_r`` (SBERT output).
    hidden_dim:
        Width of the hidden layer.
    dropout_p:
        Dropout applied during training.
    """

    def __init__(
        self,
        state_dim: int = 256,
        resource_dim: int = 768,
        hidden_dim: int = 256,
        dropout_p: float = 0.20,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + resource_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, e_r: torch.Tensor) -> torch.Tensor:
        """Return personalisation score(s) in [0, 1].

        Parameters
        ----------
        z:
            State embeddings, shape ``(batch, state_dim)``.
        e_r:
            Resource embeddings, shape ``(batch, resource_dim)``.

        Returns
        -------
        torch.Tensor, shape ``(batch,)``
        """
        x = torch.cat([z, e_r], dim=-1)
        return self.net(x).squeeze(-1)


# =============================================================================
# Risk classifier  h_ν
# =============================================================================


class RiskClassifier(nn.Module):
    """Fine-tuned RoBERTa-based risk classifier.

    In the full system this wraps a RoBERTa backbone; here the class
    provides the interface and a lightweight stub for environments
    where the full model is not available.

    Parameters
    ----------
    model_name_or_path:
        HuggingFace checkpoint for the fine-tuned model.
    use_stub:
        If ``True``, replace the model with a deterministic heuristic
        (for testing / demo purposes).
    """

    def __init__(
        self,
        model_name_or_path: str = "roberta-base",
        use_stub: bool = False,
    ) -> None:
        super().__init__()
        self.use_stub = use_stub
        if not use_stub:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.backbone = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path, num_labels=2
            )

    def forward(self, state_text: str, resource_text: str, device: str = "cpu") -> float:
        """Return estimated risk probability in [0, 1].

        Parameters
        ----------
        state_text:
            The user utterance (used to contextualise the risk assessment).
        resource_text:
            The resource description.
        device:
            Torch device string.

        Returns
        -------
        float
            Risk score in ``[0, 1]``.  Higher = more harmful.
        """
        if self.use_stub:
            # Heuristic: flag resources mentioning high-risk terms
            high_risk_terms = {
                "medication", "dosage", "prescription", "suicid", "self-harm",
                "overdose", "lethal",
            }
            combined = (state_text + " " + resource_text).lower()
            hits = sum(1 for t in high_risk_terms if t in combined)
            return min(0.95, hits * 0.15)

        enc = self.tokenizer(
            state_text,
            resource_text,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.backbone(**enc).logits
        prob = torch.softmax(logits, dim=-1)[0, 1].item()
        return prob


# =============================================================================
# Scoring module
# =============================================================================


class ScoringModule:
    """Compute all four component scores and the uncertainty term.

    Parameters
    ----------
    personalisation_net:
        Trained :class:`PersonalisationNet` instance.
    risk_classifier:
        Trained :class:`RiskClassifier` instance.
    device:
        Torch device string.
    """

    def __init__(
        self,
        personalisation_net: PersonalisationNet,
        risk_classifier: RiskClassifier,
        device: str = "cpu",
    ) -> None:
        self.pers_net = personalisation_net.to(device).eval()
        self.risk_clf = risk_classifier
        self.device = device

    # ------------------------------------------------------------------
    # Individual scores
    # ------------------------------------------------------------------

    def relevance_score(
        self, z_bar: np.ndarray | torch.Tensor, resource_embedding: np.ndarray
    ) -> float:
        """S_rel = cosine(z̄, e_r)  in [0, 1].

        Already computed during retrieval; returned here for completeness
        and for use in the uncertainty calculation.
        """
        if isinstance(z_bar, torch.Tensor):
            z_bar = z_bar.cpu().numpy()
        # Embeddings are normalised; dot product equals cosine similarity
        score = float(np.dot(z_bar, resource_embedding))
        return float(np.clip(score, 0.0, 1.0))

    def personalisation_score(
        self,
        z_bar: np.ndarray | torch.Tensor,
        resource_embedding: np.ndarray,
    ) -> float:
        """S_pers = σ(φ_ω(z̄, e_r))  in [0, 1]."""
        if isinstance(z_bar, np.ndarray):
            z_bar = torch.tensor(z_bar, dtype=torch.float32, device=self.device)
        e_r = torch.tensor(resource_embedding, dtype=torch.float32, device=self.device)
        z_bar = z_bar.unsqueeze(0)
        e_r = e_r.unsqueeze(0)
        with torch.no_grad():
            score = self.pers_net(z_bar, e_r)
        return float(score.item())

    @staticmethod
    def factual_grounding_score(is_peer_reviewed: bool) -> float:
        """S_fact ∈ {0, 1} — binary provenance indicator."""
        return 1.0 if is_peer_reviewed else 0.0

    def risk_score(
        self, user_text: str, resource_description: str
    ) -> float:
        """S_risk = h_ν(z̄, e_r)  in [0, 1].  Higher = more dangerous."""
        return self.risk_clf.forward(user_text, resource_description, device=self.device)

    # ------------------------------------------------------------------
    # Uncertainty term (Section 4.4, Eq. 3)
    # ------------------------------------------------------------------

    def uncertainty_term(
        self,
        z_bar: np.ndarray | torch.Tensor,
        resource_embedding: np.ndarray,
        z_samples: list[np.ndarray | torch.Tensor] | None = None,
    ) -> float:
        """U(a) = Var(S_rel, S_pers) over MC-dropout samples.

        If *z_samples* is provided (the full list of k MC samples) the
        variance is estimated over those samples.  If not, a scalar
        proxy is returned for compatibility (just the variance of the
        two scores computed from the mean z̄).

        Parameters
        ----------
        z_bar:
            Predictive mean state embedding.
        resource_embedding:
            Resource embedding ``e_r``.
        z_samples:
            List of k MC-dropout state samples.  Pass the samples from
            ``StateEncoder.mc_encode`` for an accurate estimate.

        Returns
        -------
        float
            Variance of the primary scores across samples.
        """
        if z_samples is not None and len(z_samples) >= 2:
            rel_scores = [self.relevance_score(z, resource_embedding) for z in z_samples]
            pers_scores = [self.personalisation_score(z, resource_embedding) for z in z_samples]
            all_scores = rel_scores + pers_scores
            return float(np.var(all_scores))
        else:
            # Fallback: variance between the two mean scores
            s_rel = self.relevance_score(z_bar, resource_embedding)
            s_pers = self.personalisation_score(z_bar, resource_embedding)
            return float(np.var([s_rel, s_pers]))

    # ------------------------------------------------------------------
    # Batch scoring
    # ------------------------------------------------------------------

    def score_resource(
        self,
        user_text: str,
        z_bar: np.ndarray | torch.Tensor,
        resource_embedding: np.ndarray,
        is_peer_reviewed: bool,
        resource_description: str,
        z_samples: list | None = None,
    ) -> dict[str, float]:
        """Compute all scores for one resource.

        Returns
        -------
        dict with keys: ``s_rel``, ``s_pers``, ``s_fact``, ``s_risk``, ``uncertainty``
        """
        return {
            "s_rel": self.relevance_score(z_bar, resource_embedding),
            "s_pers": self.personalisation_score(z_bar, resource_embedding),
            "s_fact": self.factual_grounding_score(is_peer_reviewed),
            "s_risk": self.risk_score(user_text, resource_description),
            "uncertainty": self.uncertainty_term(z_bar, resource_embedding, z_samples),
        }
