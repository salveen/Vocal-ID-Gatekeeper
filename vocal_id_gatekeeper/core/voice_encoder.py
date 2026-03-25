"""Speaker embedding extraction using SpeechBrain's pretrained ECAPA-TDNN."""

from __future__ import annotations

import logging
import threading

import numpy as np
import torch

# Monkey-patch torchaudio for SpeechBrain compatibility with torchaudio >= 2.6
# (list_audio_backends was removed; SpeechBrain 1.0.3 still calls it)
import torchaudio
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["ffmpeg"]

# Monkey-patch huggingface_hub: SpeechBrain 1.0.3 passes the removed
# `use_auth_token` kwarg to hf_hub_download; silently convert it to `token`.
# Also convert 404 errors to ValueError so SpeechBrain's try/except catches them.
import huggingface_hub as _hf_hub
_orig_hf_download = _hf_hub.hf_hub_download
def _patched_hf_download(*args, **kwargs):
    if "use_auth_token" in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    try:
        return _orig_hf_download(*args, **kwargs)
    except _hf_hub.errors.EntryNotFoundError as e:
        raise ValueError(str(e)) from e
_hf_hub.hf_hub_download = _patched_hf_download

from speechbrain.inference.speaker import SpeakerRecognition

from vocal_id_gatekeeper.config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_model: SpeakerRecognition | None = None


def _get_model() -> SpeakerRecognition:
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        logger.info(
            "Loading ECAPA-TDNN model from %s (cache: %s)",
            settings.model_source,
            settings.model_cache_dir,
        )
        _model = SpeakerRecognition.from_hparams(
            source=settings.model_source,
            savedir=settings.model_cache_dir,
        )
        logger.info("ECAPA-TDNN model loaded successfully.")
        return _model


def encode(signal: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute an L2-normalized speaker embedding from a preprocessed audio signal.

    Args:
        signal: 1-D float32 array, 16 kHz mono, speech-only (after VAD).
        sr: Sample rate (must be 16000).

    Returns:
        192-dimensional L2-normalized numpy array.
    """
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sr} Hz.")
    if signal.size == 0:
        raise ValueError("Cannot encode empty audio signal.")

    model = _get_model()
    wav = torch.from_numpy(signal).unsqueeze(0).float()

    with torch.no_grad():
        embedding = model.encode_batch(wav)

    # Shape: (1, 1, 192) → (192,)
    emb = embedding.squeeze().cpu().numpy()

    # L2-normalize
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm

    return emb


def encode_multiple(signals: list[np.ndarray], sr: int = 16000) -> np.ndarray:
    """Encode multiple signals and return the averaged, L2-normalized embedding.

    Used during enrollment to combine multiple recordings into one robust embedding.
    """
    embeddings = [encode(sig, sr) for sig in signals]
    avg = np.mean(embeddings, axis=0)

    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm

    return avg


def verify(signal_a: np.ndarray, signal_b: np.ndarray) -> tuple[float, bool]:
    """Compare two audio signals and return (score, prediction).

    Uses SpeechBrain's built-in verification method.
    """
    model = _get_model()
    wav_a = torch.from_numpy(signal_a).unsqueeze(0).float()
    wav_b = torch.from_numpy(signal_b).unsqueeze(0).float()

    with torch.no_grad():
        score, prediction = model.verify_batch(wav_a, wav_b)

    return float(score.item()), bool(prediction.item())
