"""Tests for the audio processor module."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf


class TestDecodeAudio:
    def test_decode_wav_bytes(self, sine_wave_bytes: bytes):
        from vocal_id_gatekeeper.core.audio_processor import decode_audio

        signal, sr = decode_audio(sine_wave_bytes)
        assert isinstance(signal, np.ndarray)
        assert signal.ndim == 1
        assert sr == 16000
        assert len(signal) > 0

    def test_decode_different_sample_rate(self):
        from vocal_id_gatekeeper.core.audio_processor import decode_audio

        # Create a 44.1kHz signal
        sr = 44100
        t = np.linspace(0, 1, sr, dtype=np.float32)
        signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, signal, sr, format="WAV")

        decoded, decoded_sr = decode_audio(buf.getvalue())
        assert decoded_sr == 44100
        assert decoded.ndim == 1


class TestResample:
    def test_resample_identity(self, sine_wave_16k: np.ndarray):
        from vocal_id_gatekeeper.core.audio_processor import resample

        result = resample(sine_wave_16k, 16000, 16000)
        np.testing.assert_array_equal(result, sine_wave_16k)

    def test_resample_downsample(self):
        from vocal_id_gatekeeper.core.audio_processor import resample

        signal = np.random.randn(44100).astype(np.float32)
        result = resample(signal, 44100, 16000)
        expected_len = int(len(signal) * 16000 / 44100)
        assert abs(len(result) - expected_len) < 10


class TestValidateAudio:
    def test_valid_audio(self, sine_wave_16k: np.ndarray):
        from vocal_id_gatekeeper.core.audio_processor import validate_audio

        is_valid, error = validate_audio(sine_wave_16k, 16000)
        assert is_valid
        assert error == ""

    def test_empty_audio(self):
        from vocal_id_gatekeeper.core.audio_processor import validate_audio

        is_valid, error = validate_audio(np.array([], dtype=np.float32))
        assert not is_valid
        assert "No audio" in error

    def test_too_short(self):
        from vocal_id_gatekeeper.core.audio_processor import validate_audio

        # 0.5 seconds at 16kHz
        signal = np.random.randn(8000).astype(np.float32) * 0.5
        is_valid, error = validate_audio(signal, 16000)
        assert not is_valid
        assert "too short" in error

    def test_silent_audio(self):
        from vocal_id_gatekeeper.core.audio_processor import validate_audio

        signal = np.zeros(48000, dtype=np.float32)
        is_valid, error = validate_audio(signal, 16000)
        assert not is_valid
        assert "silent" in error.lower()

    def test_clipped_audio(self):
        from vocal_id_gatekeeper.core.audio_processor import validate_audio

        # Heavily clipped signal
        signal = np.ones(48000, dtype=np.float32)
        is_valid, error = validate_audio(signal, 16000)
        assert not is_valid
        assert "clipped" in error.lower()
