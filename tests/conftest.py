"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sine_wave_16k() -> np.ndarray:
    """Generate a 3-second 440Hz sine wave at 16kHz, simulating speech-like signal."""
    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    # Mix multiple frequencies to be more speech-like
    signal = (
        0.3 * np.sin(2 * np.pi * 200 * t)
        + 0.3 * np.sin(2 * np.pi * 440 * t)
        + 0.2 * np.sin(2 * np.pi * 800 * t)
        + 0.1 * np.sin(2 * np.pi * 1200 * t)
    ).astype(np.float32)
    # Normalize to [-0.8, 0.8] to avoid clipping
    signal = signal / np.max(np.abs(signal)) * 0.8
    return signal


@pytest.fixture
def sine_wave_bytes(sine_wave_16k: np.ndarray) -> bytes:
    """Generate WAV bytes from the sine wave fixture."""
    import io
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, sine_wave_16k, 16000, format="WAV")
    return buf.getvalue()


@pytest.fixture
def random_embedding_192() -> np.ndarray:
    """A random L2-normalized 192-dim embedding."""
    rng = np.random.default_rng(42)
    emb = rng.standard_normal(192).astype(np.float32)
    emb /= np.linalg.norm(emb)
    return emb


@pytest.fixture
def similar_embedding_192(random_embedding_192: np.ndarray) -> np.ndarray:
    """An embedding close to random_embedding_192 (cosine similarity ~ 0.95)."""
    rng = np.random.default_rng(99)
    noise = rng.standard_normal(192).astype(np.float32) * 0.1
    emb = random_embedding_192 + noise
    emb /= np.linalg.norm(emb)
    return emb


@pytest.fixture
def different_embedding_192() -> np.ndarray:
    """An embedding far from random_embedding_192."""
    rng = np.random.default_rng(7)
    emb = rng.standard_normal(192).astype(np.float32)
    emb /= np.linalg.norm(emb)
    return emb
