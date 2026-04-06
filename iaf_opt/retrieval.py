"""
Dense retrieval of candidate resources from the curated base using a
SBERT bi-encoder (all-mpnet-base-v2 by default).

Resources are pre-encoded offline; at inference time only user-state
lookup is needed, making retrieval sub-millisecond for typical base
sizes (|R| ~ 10,000).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


@dataclass
class Resource:
    """One entry in the curated mental health resource base.

    Attributes
    ----------
    resource_id:
        Unique string identifier.
    title:
        Human-readable name of the resource.
    description:
        Full description / content excerpt.
    indication_profile:
        List of symptom cluster tags (e.g. ``["depression", "low_mood"]``).
    severity_range:
        Allowed severity levels (e.g. ``["mild", "moderate"]``).
    contraindications:
        List of contraindicated conditions.
    is_peer_reviewed:
        Whether the resource is from a peer-reviewed or recognised authority.
    clinical_risk_rating:
        Pre-computed risk rating in ``[0, 1]``.  Stored as metadata; not
        recomputed at inference time.
    embedding:
        Dense representation computed by the retriever (populated at
        index-build time).  ``None`` before ``build_index`` is called.
    """

    resource_id: str
    title: str
    description: str
    indication_profile: list[str] = field(default_factory=list)
    severity_range: list[str] = field(default_factory=list)
    contraindications: list[str] = field(default_factory=list)
    is_peer_reviewed: bool = False
    clinical_risk_rating: float = 0.0
    embedding: np.ndarray | None = None

    @property
    def factual_grounding_score(self) -> float:
        """Binary factuality indicator derived from provenance."""
        return 1.0 if self.is_peer_reviewed else 0.0


class ResourceRetriever:
    """SBERT-based dense retriever over the curated resource base.

    Parameters
    ----------
    model_name:
        SentenceTransformer checkpoint used to encode resources and queries.
    retrieval_threshold:
        Minimum cosine similarity *ρ* for a resource to enter the candidate
        set ``R_c``.  Calibrated on the validation set; default ``0.45``.
    device:
        Torch device string.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        retrieval_threshold: float = 0.45,
        device: str = "cpu",
    ) -> None:
        self.model = SentenceTransformer(model_name, device=device)
        self.rho = retrieval_threshold
        self.device = device
        self._resources: list[Resource] = []
        self._embeddings: np.ndarray | None = None  # (N, D)

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(self, resources: list[Resource], batch_size: int = 64) -> None:
        """Encode all resources and build the search index.

        Must be called once before :meth:`retrieve` can be used.

        Parameters
        ----------
        resources:
            All resources in the curated base ``R``.
        batch_size:
            Encoding batch size.
        """
        self._resources = resources
        texts = [f"{r.title}. {r.description}" for r in resources]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self._embeddings = embeddings  # (N, D), L2-normalised
        for res, emb in zip(resources, embeddings):
            res.embedding = emb

    def save_index(self, path: str | Path) -> None:
        """Persist resource metadata and embeddings to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        emb_path = path / "embeddings.npy"
        meta_path = path / "resources.json"
        np.save(str(emb_path), self._embeddings)
        meta = []
        for r in self._resources:
            meta.append({
                "resource_id": r.resource_id,
                "title": r.title,
                "description": r.description,
                "indication_profile": r.indication_profile,
                "severity_range": r.severity_range,
                "contraindications": r.contraindications,
                "is_peer_reviewed": r.is_peer_reviewed,
                "clinical_risk_rating": r.clinical_risk_rating,
            })
        with open(str(meta_path), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

    def load_index(self, path: str | Path) -> None:
        """Load a previously saved index."""
        path = Path(path)
        emb_path = path / "embeddings.npy"
        meta_path = path / "resources.json"
        self._embeddings = np.load(str(emb_path))
        with open(str(meta_path), encoding="utf-8") as fh:
            meta = json.load(fh)
        self._resources = []
        for i, m in enumerate(meta):
            r = Resource(**m)
            r.embedding = self._embeddings[i]
            self._resources.append(r)

    # ------------------------------------------------------------------
    # Retrieval (Algorithm step 3)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query_embedding: np.ndarray | torch.Tensor,
        top_k: int | None = None,
    ) -> list[Resource]:
        """Return all resources with cosine similarity ≥ ρ to the query.

        Parameters
        ----------
        query_embedding:
            Dense user-state vector ``z̄`` (output_dim,), L2-normalised
            (or will be normalised here).
        top_k:
            If provided, return at most *top_k* results regardless of the
            similarity threshold.  ``None`` applies only the threshold.

        Returns
        -------
        list[Resource]
            Resources sorted by descending cosine similarity.
        """
        if self._embeddings is None or not self._resources:
            raise RuntimeError("Call build_index() or load_index() before retrieve().")

        if isinstance(query_embedding, torch.Tensor):
            query_embedding = query_embedding.cpu().numpy()
        # Normalise query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm

        # Cosine similarity via dot product (embeddings are already L2-normalised)
        similarities = self._embeddings @ query_embedding  # (N,)

        # Filter by threshold
        mask = similarities >= self.rho
        indices = np.where(mask)[0]

        if len(indices) == 0:
            return []

        # Sort descending
        order = np.argsort(-similarities[indices])
        sorted_indices = indices[order]

        if top_k is not None:
            sorted_indices = sorted_indices[:top_k]

        return [self._resources[i] for i in sorted_indices]

    @property
    def resources(self) -> list[Resource]:
        return self._resources
