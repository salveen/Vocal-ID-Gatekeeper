"""Evaluation: compute Equal Error Rate (EER) for speaker verification."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve

logger = logging.getLogger(__name__)


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate.

    Args:
        y_true: Binary labels (1 = same speaker, 0 = different speaker).
        y_scores: Similarity scores.

    Returns:
        (eer, threshold) — EER value and the score threshold at EER.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)

    # EER is where FPR == 1 - TPR (i.e., FPR == FNR)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    threshold = float(interp1d(fpr, thresholds)(eer))

    return float(eer), threshold


def evaluate_directory(
    data_dir: str | Path,
    model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
    model_cache: str = "pretrained_models/spkrec-ecapa-voxceleb",
    max_pairs: int = 10000,
) -> dict:
    """Evaluate speaker verification on a directory of per-speaker segments.

    Directory structure:
        data_dir/
            speaker_A/
                seg_0000.wav
                ...
            speaker_B/
                ...

    Generates same-speaker and different-speaker pairs, computes embeddings,
    and calculates EER.

    Returns:
        Dictionary with EER, threshold, num_pairs, and per-pair results.
    """
    from vocal_id_gatekeeper.core.voice_encoder import encode

    data_dir = Path(data_dir)
    speakers = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])

    if len(speakers) < 2:
        raise ValueError("Need at least 2 speakers for evaluation.")

    # Collect all utterances per speaker
    speaker_files: dict[str, list[Path]] = {}
    for spk in speakers:
        files = sorted((data_dir / spk).glob("*.wav"))
        if files:
            speaker_files[spk] = files

    logger.info("Speakers: %d, Total files: %d", len(speaker_files), sum(len(f) for f in speaker_files.values()))

    # Compute embeddings (cache them)
    embeddings: dict[Path, np.ndarray] = {}
    for spk, files in speaker_files.items():
        for f in files:
            signal, sr = sf.read(str(f), dtype="float32")
            if sr != 16000:
                import librosa
                signal = librosa.resample(signal, orig_sr=sr, target_sr=16000)
            embeddings[f] = encode(signal)

    # Generate pairs
    same_pairs = []
    diff_pairs = []

    for spk, files in speaker_files.items():
        # Same-speaker pairs
        for f1, f2 in itertools.combinations(files, 2):
            same_pairs.append((f1, f2))

    speaker_list = list(speaker_files.keys())
    for i, spk_a in enumerate(speaker_list):
        for spk_b in speaker_list[i + 1:]:
            for f_a in speaker_files[spk_a]:
                for f_b in speaker_files[spk_b]:
                    diff_pairs.append((f_a, f_b))

    # Limit pairs
    rng = np.random.default_rng(42)
    if len(same_pairs) > max_pairs // 2:
        idx = rng.choice(len(same_pairs), max_pairs // 2, replace=False)
        same_pairs = [same_pairs[i] for i in idx]
    if len(diff_pairs) > max_pairs // 2:
        idx = rng.choice(len(diff_pairs), max_pairs // 2, replace=False)
        diff_pairs = [diff_pairs[i] for i in idx]

    logger.info("Pairs: %d same, %d different", len(same_pairs), len(diff_pairs))

    # Compute scores
    labels = []
    scores = []

    for f1, f2 in same_pairs:
        sim = float(np.dot(embeddings[f1], embeddings[f2]))
        scores.append(sim)
        labels.append(1)

    for f1, f2 in diff_pairs:
        sim = float(np.dot(embeddings[f1], embeddings[f2]))
        scores.append(sim)
        labels.append(0)

    y_true = np.array(labels)
    y_scores = np.array(scores)

    eer, threshold = compute_eer(y_true, y_scores)

    result = {
        "eer": eer,
        "eer_pct": round(eer * 100, 2),
        "threshold": threshold,
        "num_same_pairs": len(same_pairs),
        "num_diff_pairs": len(diff_pairs),
        "mean_same_score": float(y_scores[y_true == 1].mean()),
        "mean_diff_score": float(y_scores[y_true == 0].mean()),
    }

    logger.info(
        "EER: %.2f%% @ threshold=%.4f | Same mean: %.4f | Diff mean: %.4f",
        result["eer_pct"],
        result["threshold"],
        result["mean_same_score"],
        result["mean_diff_score"],
    )

    return result
