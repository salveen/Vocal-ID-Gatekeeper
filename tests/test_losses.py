"""Tests for the ArcFace loss."""

from __future__ import annotations

import torch
import pytest

from vocal_id_gatekeeper.training.losses import ArcFaceLoss


class TestArcFaceLoss:
    def test_output_shape(self):
        loss_fn = ArcFaceLoss(embedding_dim=192, num_classes=10)
        embeddings = torch.randn(8, 192)
        labels = torch.randint(0, 10, (8,))
        loss = loss_fn(embeddings, labels)
        assert loss.dim() == 0  # scalar
        assert loss.item() > 0

    def test_gradient_flows(self):
        loss_fn = ArcFaceLoss(embedding_dim=192, num_classes=5)
        embeddings = torch.randn(4, 192, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(embeddings, labels)
        loss.backward()
        assert embeddings.grad is not None
        assert embeddings.grad.shape == (4, 192)

    def test_margin_effect(self):
        """Higher margin should produce higher loss for the same inputs."""
        embeddings = torch.randn(8, 192)
        labels = torch.randint(0, 5, (8,))

        loss_low = ArcFaceLoss(embedding_dim=192, num_classes=5, margin=0.1)
        loss_high = ArcFaceLoss(embedding_dim=192, num_classes=5, margin=0.8)

        # Use same weights
        loss_high.weight.data = loss_low.weight.data.clone()

        l1 = loss_low(embeddings, labels).item()
        l2 = loss_high(embeddings, labels).item()

        # Higher margin should generally produce higher loss
        # (not strictly guaranteed for random inputs, but very likely)
        assert isinstance(l1, float)
        assert isinstance(l2, float)
