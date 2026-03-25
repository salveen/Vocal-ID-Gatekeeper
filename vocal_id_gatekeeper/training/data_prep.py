"""Data preparation: video → audio extraction and speaker diarization."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def extract_audio_from_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    sample_rate: int = 16000,
) -> Path:
    """Extract audio track from a video file using ffmpeg.

    Args:
        video_path: Path to the video file.
        output_path: Where to save the WAV file. Default: same name, .wav extension.
        sample_rate: Target sample rate.

    Returns:
        Path to the extracted WAV file.
    """
    video_path = Path(video_path)
    if output_path is None:
        output_path = video_path.with_suffix(".wav")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",                     # no video
        "-acodec", "pcm_s16le",    # 16-bit PCM
        "-ar", str(sample_rate),   # sample rate
        "-ac", "1",                # mono
        "-y",                      # overwrite
        str(output_path),
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[:500]}")

    logger.info("Extracted audio: %s → %s", video_path, output_path)
    return output_path


def diarize_speakers(
    audio_path: str | Path,
    hf_token: str | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Run speaker diarization on an audio file.

    Requires pyannote.audio and a HuggingFace token.

    Args:
        audio_path: Path to mono 16kHz WAV.
        hf_token: HuggingFace API token for pyannote model access.

    Returns:
        Mapping of speaker_id → list of (start_sec, end_sec) segments.
    """
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )

    diarization = pipeline(str(audio_path))

    speakers: dict[str, list[tuple[float, float]]] = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        speakers.setdefault(speaker, []).append((turn.start, turn.end))

    logger.info(
        "Diarization complete: %d speakers found in %s",
        len(speakers),
        audio_path,
    )
    return speakers


def segment_audio(
    audio_path: str | Path,
    segments: list[tuple[float, float]],
    sample_rate: int = 16000,
    min_duration_sec: float = 1.5,
) -> list[np.ndarray]:
    """Extract audio segments from a WAV file.

    Args:
        audio_path: Path to mono WAV file.
        segments: List of (start_sec, end_sec) tuples.
        sample_rate: Expected sample rate.
        min_duration_sec: Skip segments shorter than this.

    Returns:
        List of numpy arrays (float32), one per valid segment.
    """
    signal, sr = sf.read(str(audio_path), dtype="float32")
    if sr != sample_rate:
        import librosa
        signal = librosa.resample(signal, orig_sr=sr, target_sr=sample_rate)

    results = []
    for start, end in segments:
        if (end - start) < min_duration_sec:
            continue
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        chunk = signal[start_sample:end_sample]
        if chunk.size > 0:
            results.append(chunk)

    return results


def prepare_dataset_from_videos(
    video_dir: str | Path,
    output_dir: str | Path,
    hf_token: str | None = None,
) -> dict[str, list[Path]]:
    """Full pipeline: videos → audio extraction → diarization → per-speaker segments.

    Args:
        video_dir: Directory of video files.
        output_dir: Where to save per-speaker segment WAV files.
        hf_token: HuggingFace token for pyannote.

    Returns:
        Mapping of speaker_id → list of segment file paths.
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_extensions = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"}
    speaker_files: dict[str, list[Path]] = {}

    for video_file in sorted(video_dir.iterdir()):
        if video_file.suffix.lower() not in video_extensions:
            continue

        logger.info("Processing video: %s", video_file.name)

        # Extract audio
        audio_path = output_dir / f"{video_file.stem}.wav"
        extract_audio_from_video(video_file, audio_path)

        # Diarize
        speakers = diarize_speakers(audio_path, hf_token)

        # Segment per speaker
        for speaker_id, segments in speakers.items():
            global_speaker = f"{video_file.stem}_{speaker_id}"
            speaker_dir = output_dir / global_speaker
            speaker_dir.mkdir(exist_ok=True)

            chunks = segment_audio(audio_path, segments)
            paths = []
            for i, chunk in enumerate(chunks):
                seg_path = speaker_dir / f"seg_{i:04d}.wav"
                sf.write(str(seg_path), chunk, 16000)
                paths.append(seg_path)

            speaker_files[global_speaker] = paths
            logger.info("  Speaker %s: %d segments", global_speaker, len(paths))

    return speaker_files
