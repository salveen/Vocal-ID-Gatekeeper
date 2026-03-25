"""Cosine similarity scoring and authentication decision logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vocal_id_gatekeeper.config import settings


@dataclass(frozen=True)
class AuthResult:
    granted: bool
    matched_label: str | None
    matched_profile_id: int | None
    cosine_similarity: float
    cosine_distance: float

    @property
    def confidence_pct(self) -> float:
        """Similarity as a 0-100% confidence score."""
        return round(max(0.0, self.cosine_similarity) * 100, 1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized vectors.

    For L2-normalized vectors, this is simply the dot product.
    """
    return float(np.dot(a, b))


def authenticate(
    query_embedding: np.ndarray,
    profile_embeddings: list[tuple[int, str, np.ndarray]],
    threshold: float | None = None,
) -> AuthResult:
    """Compare a query embedding against all enrolled profiles.

    Args:
        query_embedding: 192-dim L2-normalized embedding of the speaker to verify.
        profile_embeddings: List of (profile_id, label, embedding) tuples.
        threshold: Cosine distance threshold. If best_distance <= threshold, access granted.
                   Default from settings (0.25, meaning similarity >= 0.75).

    Returns:
        AuthResult with match details.
    """
    threshold = threshold if threshold is not None else settings.similarity_threshold

    if not profile_embeddings:
        return AuthResult(
            granted=False,
            matched_label=None,
            matched_profile_id=None,
            cosine_similarity=0.0,
            cosine_distance=1.0,
        )

    best_sim = -1.0
    best_id = None
    best_label = None

    for pid, label, emb in profile_embeddings:
        sim = cosine_similarity(query_embedding, np.asarray(emb))
        if sim > best_sim:
            best_sim = sim
            best_id = pid
            best_label = label

    distance = 1.0 - best_sim
    granted = distance <= threshold

    return AuthResult(
        granted=granted,
        matched_label=best_label if granted else None,
        matched_profile_id=best_id if granted else None,
        cosine_similarity=best_sim,
        cosine_distance=distance,
    )
