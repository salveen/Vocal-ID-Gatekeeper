"""PyTorch Dataset for speaker verification training."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


class SpeakerDataset(Dataset):
    """Dataset that yields (waveform, speaker_label) pairs.

    Directory structure:
        data_dir/
            speaker_0/
                seg_0000.wav
                seg_0001.wav
            speaker_1/
                ...
    """

    def __init__(
        self,
        data_dir: str | Path,
        sample_rate: int = 16000,
        max_duration_sec: float = 5.0,
        augment: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration_sec * sample_rate)
        self.augment = augment

        data_dir = Path(data_dir)
        self.speakers: list[str] = sorted(
            [d.name for d in data_dir.iterdir() if d.is_dir()]
        )
        self.speaker_to_idx = {s: i for i, s in enumerate(self.speakers)}

        self.samples: list[tuple[Path, int]] = []
        for speaker in self.speakers:
            speaker_dir = data_dir / speaker
            for wav_file in sorted(speaker_dir.glob("*.wav")):
                self.samples.append((wav_file, self.speaker_to_idx[speaker]))

        # Augmentation transforms
        self._noise = torchaudio.transforms.Vol(gain=0.005, gain_type="amplitude")
        self._speed_perturb_factors = [0.9, 0.95, 1.0, 1.05, 1.1]

    @property
    def num_speakers(self) -> int:
        return len(self.speakers)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        signal, sr = sf.read(str(path), dtype="float32")

        # Resample if needed
        if sr != self.sample_rate:
            import librosa
            signal = librosa.resample(signal, orig_sr=sr, target_sr=self.sample_rate)

        # Truncate or pad
        if len(signal) > self.max_samples:
            start = random.randint(0, len(signal) - self.max_samples)
            signal = signal[start : start + self.max_samples]
        elif len(signal) < self.max_samples:
            pad = self.max_samples - len(signal)
            signal = np.pad(signal, (0, pad), mode="constant")

        wav = torch.from_numpy(signal).float()

        if self.augment:
            wav = self._apply_augmentation(wav)

        return wav, label

    def _apply_augmentation(self, wav: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations: noise, speed perturbation."""
        # Additive noise (50% probability)
        if random.random() < 0.5:
            noise = torch.randn_like(wav) * random.uniform(0.001, 0.01)
            wav = wav + noise

        # Speed perturbation (30% probability)
        if random.random() < 0.3:
            factor = random.choice(self._speed_perturb_factors)
            if factor != 1.0:
                effects = [["speed", str(factor)], ["rate", str(self.sample_rate)]]
                wav_2d = wav.unsqueeze(0)
                wav_aug, _ = torchaudio.sox_effects.apply_effects_tensor(
                    wav_2d, self.sample_rate, effects
                )
                wav = wav_aug.squeeze(0)
                # Re-truncate/pad after speed change
                if wav.shape[0] > self.max_samples:
                    wav = wav[: self.max_samples]
                elif wav.shape[0] < self.max_samples:
                    wav = torch.nn.functional.pad(
                        wav, (0, self.max_samples - wav.shape[0])
                    )

        return wav
