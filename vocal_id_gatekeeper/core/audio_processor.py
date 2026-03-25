"""Audio preprocessing pipeline: decode, resample, VAD, validation."""

from __future__ import annotations

import io
import logging
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch

from vocal_id_gatekeeper.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Silero VAD (loaded lazily, thread-safe after init)
# ---------------------------------------------------------------------------
_vad_model = None
_vad_utils = None


def _get_vad():
    global _vad_model, _vad_utils
    if _vad_model is None:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        _vad_model = model
        _vad_utils = utils
    return _vad_model, _vad_utils


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def decode_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes (WAV, WebM, OGG, etc.) into a float32 mono signal.

    Uses ffmpeg to convert any format to WAV first, which handles
    WebM/Opus from the browser's MediaRecorder.

    Returns (signal, sample_rate).
    """
    # First try reading directly (works for WAV, FLAC, OGG-vorbis)
    try:
        signal, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if signal.ndim > 1:
            signal = np.mean(signal, axis=1)
        return signal, sr
    except Exception:
        pass

    # Fallback: use ffmpeg to convert to WAV (handles WebM/Opus, MP3, etc.)
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=True) as tmp_in:
        tmp_in.write(audio_bytes)
        tmp_in.flush()

        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", tmp_in.name,
                "-ac", "1",           # mono
                "-ar", "16000",       # 16 kHz
                "-f", "wav",          # output format
                "-acodec", "pcm_s16le",
                "pipe:1",             # write to stdout
            ],
            capture_output=True,
            timeout=15,
        )

    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise RuntimeError(f"ffmpeg failed to decode audio: {stderr[:300]}")

    signal, sr = sf.read(io.BytesIO(result.stdout), dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)
    return signal, sr


def resample(signal: np.ndarray, orig_sr: int, target_sr: int | None = None) -> np.ndarray:
    """Resample signal to target sample rate (default: 16 kHz)."""
    import librosa

    target_sr = target_sr or settings.sample_rate
    if orig_sr == target_sr:
        return signal
    return librosa.resample(signal, orig_sr=orig_sr, target_sr=target_sr)


def remove_silence(signal: np.ndarray, sr: int | None = None) -> np.ndarray:
    """Remove non-speech segments using Silero VAD.

    Returns only the speech frames concatenated.
    """
    sr = sr or settings.sample_rate
    model, utils = _get_vad()
    get_speech_timestamps = utils[0]

    wav_tensor = torch.from_numpy(signal).float()
    if wav_tensor.dim() > 1:
        wav_tensor = wav_tensor.squeeze()

    speech_timestamps = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=sr,
        threshold=settings.vad_threshold,
        min_speech_duration_ms=250,
        min_silence_duration_ms=100,
    )

    if not speech_timestamps:
        return np.array([], dtype=np.float32)

    chunks = [signal[ts["start"]:ts["end"]] for ts in speech_timestamps]
    return np.concatenate(chunks)


def validate_audio(signal: np.ndarray, sr: int | None = None) -> tuple[bool, str]:
    """Validate that the audio meets quality requirements.

    Returns (is_valid, error_message).
    """
    sr = sr or settings.sample_rate

    if signal.size == 0:
        return False, "No audio detected."

    duration_sec = len(signal) / sr

    if duration_sec < settings.min_speech_duration_sec:
        return False, (
            f"Audio too short: {duration_sec:.1f}s of speech detected, "
            f"minimum is {settings.min_speech_duration_sec}s."
        )

    if duration_sec > settings.max_audio_duration_sec:
        return False, (
            f"Audio too long: {duration_sec:.1f}s, maximum is {settings.max_audio_duration_sec}s."
        )

    # Check for clipping (>1% of samples at max amplitude)
    peak = np.max(np.abs(signal))
    if peak < 1e-6:
        return False, "Audio is silent."
    clipped_ratio = np.mean(np.abs(signal) > 0.99)
    if clipped_ratio > 0.01:
        return False, "Audio is heavily clipped. Please record at a lower volume."

    return True, ""


def preprocess(audio_bytes: bytes) -> tuple[np.ndarray, str]:
    """Full preprocessing pipeline: decode → resample → VAD → validate.

    Returns (processed_signal_16kHz, error_message).
    error_message is empty string on success.
    """
    signal, orig_sr = decode_audio(audio_bytes)
    signal = resample(signal, orig_sr)
    speech = remove_silence(signal)

    is_valid, error_msg = validate_audio(speech)
    if not is_valid:
        return np.array([], dtype=np.float32), error_msg

    return speech, ""
