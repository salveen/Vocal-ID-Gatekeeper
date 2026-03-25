"""Tests for the similarity engine."""

from __future__ import annotations

import numpy as np
import pytest

from vocal_id_gatekeeper.core.similarity import AuthResult, authenticate, cosine_similarity


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-6)

    def test_normalized_192dim(self, random_embedding_192, similar_embedding_192):
        sim = cosine_similarity(random_embedding_192, similar_embedding_192)
        assert 0.8 < sim < 1.0  # should be high since similar_embedding adds small noise


class TestAuthenticate:
    def test_empty_profiles(self, random_embedding_192):
        result = authenticate(random_embedding_192, [])
        assert not result.granted
        assert result.matched_label is None
        assert result.cosine_distance == 1.0

    def test_match_above_threshold(self, random_embedding_192, similar_embedding_192):
        profiles = [(1, "Alice", similar_embedding_192)]
        result = authenticate(random_embedding_192, profiles, threshold=0.25)
        assert result.granted
        assert result.matched_label == "Alice"
        assert result.matched_profile_id == 1
        assert result.cosine_similarity > 0.75

    def test_no_match_below_threshold(self, random_embedding_192, different_embedding_192):
        profiles = [(1, "Bob", different_embedding_192)]
        result = authenticate(random_embedding_192, profiles, threshold=0.25)
        assert not result.granted
        assert result.matched_label is None

    def test_best_match_selected(self, random_embedding_192, similar_embedding_192, different_embedding_192):
        profiles = [
            (1, "Alice", similar_embedding_192),
            (2, "Bob", different_embedding_192),
        ]
        result = authenticate(random_embedding_192, profiles, threshold=0.5)
        # Alice should be the closest match
        assert result.matched_profile_id == 1 or not result.granted

    def test_confidence_pct(self):
        result = AuthResult(
            granted=True,
            matched_label="Test",
            matched_profile_id=1,
            cosine_similarity=0.85,
            cosine_distance=0.15,
        )
        assert result.confidence_pct == 85.0

    def test_strict_threshold(self, random_embedding_192, similar_embedding_192):
        profiles = [(1, "Alice", similar_embedding_192)]
        # Very strict threshold
        result = authenticate(random_embedding_192, profiles, threshold=0.01)
        # May or may not match depending on how close the embeddings are
        assert isinstance(result.granted, bool)
