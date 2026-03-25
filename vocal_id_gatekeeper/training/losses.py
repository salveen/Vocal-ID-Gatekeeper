"""ArcFace loss for discriminative speaker embedding learning."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """Additive Angular Margin Loss (ArcFace).

    Pushes embeddings of the same speaker closer together in angular space
    while pushing different speakers apart.

    Reference: Deng et al., "ArcFace: Additive Angular Margin Loss for
    Deep Face Recognition", CVPR 2019.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        margin: float = 0.5,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        # Enforce monotonic decrease of cos(theta + m) in [0, pi]
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute ArcFace loss.

        Args:
            embeddings: (batch, embedding_dim) L2-normalized embeddings.
            labels: (batch,) integer class labels.

        Returns:
            Scalar loss value.
        """
        # Normalize weight and embeddings
        w = F.normalize(self.weight, dim=1)
        x = F.normalize(embeddings, dim=1)

        # Cosine similarity: (batch, num_classes)
        cosine = F.linear(x, w)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # ArcCos
        sine = torch.sqrt(1.0 - cosine.pow(2))

        # cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # When cos(theta) < cos(pi - m), use cos(theta) - mm as fallback
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot encode targets
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        # Apply margin only to the target class
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        logits *= self.scale

        return F.cross_entropy(logits, labels)
