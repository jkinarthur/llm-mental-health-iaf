"""
State encoder with Monte Carlo dropout for user psychological state
inference and uncertainty quantification.

The encoder is initialised from MentalBERT and fine-tuned on domain-
specific mental health conversational data.  Multiple stochastic forward
passes with dropout active yield a distribution over state representations
from which predictive mean and variance are computed (Gal & Ghahramani,
2016).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class StateEncoder(nn.Module):
    """MentalBERT-based encoder with MC-dropout uncertainty estimation.

    Parameters
    ----------
    model_name_or_path:
        HuggingFace model identifier or local path.  Defaults to the
        MentalBERT checkpoint (``mental/mental-bert-base-uncased``).
    hidden_dim:
        Dimension of the intermediate projection layer.
    output_dim:
        Dimension of the output state representation ``z``.
    dropout_p:
        Dropout probability used during both training and MC inference.
    max_length:
        Maximum token length for the tokenizer.
    """

    def __init__(
        self,
        model_name_or_path: str = "mental/mental-bert-base-uncased",
        hidden_dim: int = 512,
        output_dim: int = 256,
        dropout_p: float = 0.20,
        max_length: int = 512,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.backbone = AutoModel.from_pretrained(model_name_or_path)

        bert_dim = self.backbone.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(bert_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, output_dim),
        )
        self.dropout_p = dropout_p
        self._mc_dropout_enabled = False

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return a state embedding for a batch of tokenised inputs."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token representation
        cls = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls)

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def encode(self, text: str | list[str], device: str = "cpu") -> torch.Tensor:
        """Tokenise *text* and return state embedding(s).

        Parameters
        ----------
        text:
            A single utterance or a list of utterances.
        device:
            Torch device string.

        Returns
        -------
        torch.Tensor of shape ``(batch, output_dim)``.
        """
        if isinstance(text, str):
            text = [text]
        enc = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            return self.forward(**enc)

    # ------------------------------------------------------------------
    # MC-Dropout uncertainty estimation (Algorithm step 1)
    # ------------------------------------------------------------------

    def mc_encode(
        self,
        text: str,
        k: int = 20,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, float]:
        """Return (mean_z, sigma2_z) over *k* stochastic forward passes.

        Enabling dropout at inference time turns the neural network into
        an approximate Bayesian model (Gal & Ghahramani, 2016). The
        predictive variance ``sigma2_z`` is used as the uncertainty proxy
        that drives the escalation decision in IAF-OPT.

        Parameters
        ----------
        text:
            A single user utterance.
        k:
            Number of MC-dropout samples.
        device:
            Torch device string.

        Returns
        -------
        mean_z : torch.Tensor, shape ``(output_dim,)``
            Predictive mean state representation.
        sigma2_z : float
            Scalar predictive variance (mean over output dimensions).
        """
        self._enable_mc_dropout()
        enc = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {kk: vv.to(device) for kk, vv in enc.items()}

        samples: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(k):
                z = self.forward(**enc)  # (1, output_dim)
                samples.append(z.squeeze(0))

        stack = torch.stack(samples, dim=0)  # (k, output_dim)
        mean_z = stack.mean(dim=0)             # (output_dim,)
        sigma2_z = float(stack.var(dim=0).mean().item())
        self._disable_mc_dropout()
        return mean_z, sigma2_z

    # ------------------------------------------------------------------
    # Internal dropout management
    # ------------------------------------------------------------------

    def _enable_mc_dropout(self) -> None:
        """Keep dropout active during inference."""
        self.train()

    def _disable_mc_dropout(self) -> None:
        """Restore evaluation mode."""
        self.eval()
