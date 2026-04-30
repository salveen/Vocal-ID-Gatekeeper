"""Shared utilities for the fine-tuning pipeline.

Used by both training.ipynb and evaluation.ipynb. Provides:

- ProjectionHead     trainable residual MLP applied on top of frozen ECAPA embeddings.
- AngleProtoLoss     verification-native batch-internal contrastive loss.
- PKSampler          yields P speakers x K utterances per batch.
- AudioAugment       RIR + MUSAN + low-pass + speed perturb + time-domain masking.
- compute_eer        Equal Error Rate from labels and similarity scores.
- build_trial_pairs  same/different pair generation from a {speaker: embeddings} dict.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler


EMBED_DIM = 192
PROJ_HIDDEN = 256


class ProjectionHead(nn.Module):
    """Residual MLP head trained on top of frozen ECAPA embeddings.

    Linear(192, 256) -> BN -> ReLU -> Linear(256, 192), added to the input
    and then L2-normalized. Initialized so the residual branch starts at
    zero, meaning an untrained head is the identity (after L2 norm). This
    prevents destroying the pretrained embedding manifold during the first
    few optimization steps.
    """

    def __init__(self, embed_dim: int = EMBED_DIM, hidden: int = PROJ_HIDDEN, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, embed_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(F.relu(self.bn(self.fc1(x))))
        return F.normalize(x + self.fc2(h), dim=-1)


class AngleProtoLoss(nn.Module):
    """Angular Prototypical Loss (Chung et al., 2020).

    Each batch must arrive grouped by speaker: ``[s0_u0, s0_u1, ..., s0_u{K-1},
    s1_u0, ...]`` for P speakers x K utterances. Utterances ``0..K-2`` of each
    speaker form the support set whose mean is the prototype; utterance K-1
    is the query. Cross-entropy is computed over the cosine similarity of
    each query against all P prototypes.
    """

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    def forward(self, embeddings: torch.Tensor, P: int, K: int):
        if embeddings.shape[0] != P * K:
            raise ValueError(
                f"AngleProto expects exactly P*K embeddings, got {embeddings.shape[0]} "
                f"for P={P}, K={K}"
            )
        if K < 2:
            raise ValueError(f"AngleProto needs K>=2 utterances per speaker, got K={K}")

        x = embeddings.view(P, K, -1)
        proto = F.normalize(x[:, :K - 1, :].mean(dim=1), dim=-1)  # (P, D)
        query = F.normalize(x[:, K - 1, :], dim=-1)              # (P, D)

        sim = self.w * (query @ proto.t()) + self.b
        labels = torch.arange(P, device=embeddings.device)
        loss = F.cross_entropy(sim, labels)
        with torch.no_grad():
            acc = (sim.argmax(dim=1) == labels).float().mean().item()
        return loss, acc


class PKSampler(Sampler):
    """Batch sampler yielding indices for P speakers x K utterances per batch.

    Speakers with fewer than K samples are oversampled with replacement so
    that every batch is full. The sampler exposes a fixed number of batches
    per "epoch" (``num_batches``), independent of dataset size — this is the
    natural unit when you train against a contrastive loss rather than
    against the full sample set.
    """

    def __init__(self, labels, P: int, K: int, num_batches: int | None = None):
        self.labels = list(labels)
        self.P = P
        self.K = K

        self.label_to_indices: dict[int, list[int]] = {}
        for idx, lab in enumerate(self.labels):
            self.label_to_indices.setdefault(int(lab), []).append(idx)
        self.unique_labels = sorted(self.label_to_indices.keys())

        if len(self.unique_labels) < P:
            raise ValueError(
                f"PKSampler needs at least P={P} speakers, got "
                f"{len(self.unique_labels)}"
            )

        if num_batches is None:
            num_batches = max(1, len(self.labels) // (P * K))
        self.num_batches = num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            speakers = random.sample(self.unique_labels, self.P)
            batch: list[int] = []
            for s in speakers:
                pool = self.label_to_indices[s]
                if len(pool) >= self.K:
                    batch.extend(random.sample(pool, self.K))
                else:
                    batch.extend(random.choices(pool, k=self.K))
            yield batch

    def __len__(self):
        return self.num_batches


class AudioAugment:
    """Waveform-domain augmentation: RIR + MUSAN noise + low-pass + speed + time-mask.

    SpecAugment proper operates on log-mel features, which would require
    monkey-patching SpeechBrain's encoder. We use a lightweight time-domain
    proxy (random short zero-masks) instead — empirically similar regularizing
    effect and trivially compatible with the frozen encoder.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        rir_dir: str | None = None,
        musan_dir: str | None = None,
        p_rir: float = 0.4,
        p_noise: float = 0.4,
        p_specaug: float = 0.5,
        p_lowpass: float = 0.2,
        p_speed: float = 0.3,
    ):
        self.sample_rate = sample_rate
        self.p_rir = p_rir
        self.p_noise = p_noise
        self.p_specaug = p_specaug
        self.p_lowpass = p_lowpass
        self.p_speed = p_speed
        self.speed_factors = [0.9, 0.95, 1.0, 1.05, 1.1]

        self.rirs: list[Path] = []
        self.noises: list[Path] = []
        if rir_dir and Path(rir_dir).exists():
            self.rirs = sorted(Path(rir_dir).rglob("*.wav"))
        if musan_dir and Path(musan_dir).exists():
            self.noises = sorted(Path(musan_dir).rglob("*.wav"))

    def _load_audio_clip(self, path: Path, target_len: int) -> torch.Tensor:
        import soundfile as sf
        sig, sr = sf.read(str(path), dtype="float32")
        if sig.ndim > 1:
            sig = sig.mean(axis=1)
        if sr != self.sample_rate:
            import librosa
            sig = librosa.resample(sig, orig_sr=sr, target_sr=self.sample_rate)
        if len(sig) >= target_len:
            start = random.randint(0, len(sig) - target_len)
            sig = sig[start:start + target_len]
        else:
            sig = np.pad(sig, (0, target_len - len(sig)))
        return torch.from_numpy(sig.astype(np.float32))

    def _convolve_rir(self, wav: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
        out = F.conv1d(
            wav.view(1, 1, -1),
            rir.flip(0).view(1, 1, -1),
            padding=rir.shape[0] - 1,
        ).view(-1)
        out = out[: wav.shape[0]]
        peak_in = wav.abs().max().clamp(min=1e-6)
        peak_out = out.abs().max().clamp(min=1e-6)
        return out * (peak_in / peak_out)

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        target_len = wav.shape[0]

        if random.random() < self.p_speed:
            f = random.choice(self.speed_factors)
            if f != 1.0:
                new_len = max(1, int(wav.shape[0] / f))
                wav = F.interpolate(
                    wav.view(1, 1, -1),
                    size=new_len,
                    mode="linear",
                    align_corners=False,
                ).view(-1)
                if wav.shape[0] >= target_len:
                    wav = wav[:target_len]
                else:
                    wav = F.pad(wav, (0, target_len - wav.shape[0]))

        if self.rirs and random.random() < self.p_rir:
            try:
                import soundfile as sf
                rir_path = random.choice(self.rirs)
                rir, sr = sf.read(str(rir_path), dtype="float32")
                if rir.ndim > 1:
                    rir = rir.mean(axis=1)
                if sr != self.sample_rate:
                    import librosa
                    rir = librosa.resample(rir, orig_sr=sr, target_sr=self.sample_rate)
                rir = rir[: int(0.5 * self.sample_rate)]
                rir = rir / (np.abs(rir).max() + 1e-8)
                wav = self._convolve_rir(wav, torch.from_numpy(rir.astype(np.float32)))
            except Exception:
                pass

        if self.noises and random.random() < self.p_noise:
            try:
                noise = self._load_audio_clip(random.choice(self.noises), target_len)
                snr_db = random.uniform(5.0, 20.0)
                sig_pow = (wav ** 2).mean().clamp(min=1e-10)
                noise_pow = (noise ** 2).mean().clamp(min=1e-10)
                scale = (sig_pow / noise_pow / (10 ** (snr_db / 10))).sqrt()
                wav = wav + scale * noise
            except Exception:
                pass

        if random.random() < self.p_lowpass:
            import torchaudio
            cutoff = random.uniform(4000.0, 7000.0)
            wav = torchaudio.functional.lowpass_biquad(wav, self.sample_rate, cutoff)

        if random.random() < self.p_specaug:
            wav = wav.clone()
            for _ in range(random.randint(1, 2)):
                mask_len = random.randint(
                    max(1, int(0.05 * target_len)),
                    max(2, int(0.15 * target_len)),
                )
                start = random.randint(0, max(0, target_len - mask_len))
                wav[start:start + mask_len] = 0.0

        return wav


def compute_eer(y_true, y_scores) -> float:
    """Equal Error Rate from binary labels and similarity scores."""
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def build_trial_pairs(
    embeddings_by_speaker: dict[str, list[np.ndarray]],
    max_pairs_per_kind: int | None = None,
    seed: int = 42,
):
    """Build same/different speaker trial pairs and return (y_true, y_score)."""
    rng = random.Random(seed)
    speakers = sorted(embeddings_by_speaker.keys())

    same_pairs: list[tuple] = []
    for spk in speakers:
        embs = embeddings_by_speaker[spk]
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                same_pairs.append((embs[i], embs[j]))

    diff_pairs: list[tuple] = []
    for i in range(len(speakers)):
        for j in range(i + 1, len(speakers)):
            for ea in embeddings_by_speaker[speakers[i]]:
                for eb in embeddings_by_speaker[speakers[j]]:
                    diff_pairs.append((ea, eb))

    if max_pairs_per_kind:
        if len(same_pairs) > max_pairs_per_kind:
            same_pairs = rng.sample(same_pairs, max_pairs_per_kind)
        if len(diff_pairs) > max_pairs_per_kind:
            diff_pairs = rng.sample(diff_pairs, max_pairs_per_kind)

    y_true = [1] * len(same_pairs) + [0] * len(diff_pairs)
    y_score = [float(np.dot(a, b)) for a, b in same_pairs + diff_pairs]
    return y_true, y_score
