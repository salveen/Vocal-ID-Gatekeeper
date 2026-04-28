"""Speaker embedding extraction using SpeechBrain's pretrained ECAPA-TDNN.

If a fine-tuned projection head is available (see config.fine_tuned_checkpoint),
it is loaded on top of the frozen pretrained backbone and applied to every
embedding before normalization. This is the deployment path used by enrollment
and authentication.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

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
from vocal_id_gatekeeper.training_utils import ProjectionHead

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_model: SpeakerRecognition | None = None
_projection: ProjectionHead | None = None  # None if fine-tuned head is not available


def _load_projection_head() -> ProjectionHead | None:
    """Load the fine-tuned projection head if configured and present.

    Returns None if `use_fine_tuned` is False or the checkpoint file is missing.
    Failures during load are logged and return None — we always fall back to
    the pretrained-only path rather than crashing the app.
    """
    if not getattr(settings, "use_fine_tuned", False):
        return None
    ckpt_path = getattr(settings, "fine_tuned_checkpoint", None)
    if not ckpt_path:
        return None
    p = Path(ckpt_path)
    if not p.exists():
        logger.info("Fine-tuned checkpoint %s not found; using pretrained only.", p)
        return None
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:  # weights_only=True can fail for older torch / pickled checkpoints
        ckpt = torch.load(str(p), map_location="cpu")

    if "projection_state_dict" not in ckpt:
        logger.warning(
            "Checkpoint %s has no 'projection_state_dict' (likely from the old "
            "ArcFace training pipeline). Using pretrained only — re-run training.ipynb.",
            p,
        )
        return None

    head = ProjectionHead()
    head.load_state_dict(ckpt["projection_state_dict"])
    head.eval()
    epoch = ckpt.get("epoch", "?")
    val_eer = ckpt.get("val_eer", None)
    eer_str = f"{val_eer * 100:.2f}%" if isinstance(val_eer, (int, float)) else "?"
    logger.info("Loaded fine-tuned projection head from %s (epoch=%s, val_eer=%s)",
                p, epoch, eer_str)
    return head


def _get_model() -> tuple[SpeakerRecognition, ProjectionHead | None]:
    global _model, _projection
    if _model is not None:
        return _model, _projection
    with _lock:
        if _model is not None:
            return _model, _projection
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
        _projection = _load_projection_head()
        return _model, _projection


def _encode_tensor(wav: torch.Tensor) -> np.ndarray:
    """tensor → 192-d L2-normalized numpy embedding (with projection if loaded)."""
    model, projection = _get_model()
    with torch.no_grad():
        emb = model.encode_batch(wav).squeeze(1)            # (1, 1, 192) → (1, 192)
        emb = torch.nn.functional.normalize(emb, dim=-1)    # required: ECAPA output is not unit-norm
        if projection is not None:
            emb = projection(emb)                           # residual + L2-normalize inside head
    return emb.squeeze(0).cpu().numpy()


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

    wav = torch.from_numpy(signal).unsqueeze(0).float()
    return _encode_tensor(wav)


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
    """Compare two audio signals and return (cosine_similarity, prediction).

    Uses our `encode()` (which includes the fine-tuned projection head) so the
    score is always consistent with enrollment-time embeddings.
    """
    emb_a = encode(signal_a)
    emb_b = encode(signal_b)
    score = float(np.dot(emb_a, emb_b))
    prediction = score >= (1.0 - settings.similarity_threshold)
    return score, bool(prediction)
