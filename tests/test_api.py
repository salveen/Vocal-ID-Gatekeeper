"""Tests for the REST API endpoints (requires running PostgreSQL)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient


def _make_wav_bytes(duration: float = 3.0, sr: int = 16000) -> bytes:
    """Create test WAV audio bytes."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    signal = (
        0.3 * np.sin(2 * np.pi * 200 * t)
        + 0.3 * np.sin(2 * np.pi * 440 * t)
        + 0.1 * np.sin(2 * np.pi * 800 * t)
    ).astype(np.float32) * 0.7
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
async def client():
    """Create an async test client for the API."""
    from vocal_id_gatekeeper.api.routes import api_app

    transport = ASGITransport(app=api_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
class TestAPIProfiles:
    @pytest.mark.skipif(
        True,
        reason="Requires running PostgreSQL with pgvector — run manually",
    )
    async def test_list_profiles_empty(self, client):
        resp = await client.get("/api/profiles")
        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.skipif(
        True,
        reason="Requires running PostgreSQL with pgvector — run manually",
    )
    async def test_enroll_and_list(self, client):
        wav = _make_wav_bytes()
        resp = await client.post(
            "/api/enroll",
            data={"label": "TestUser"},
            files={"audio": ("test.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] == "TestUser"

        # Should appear in list
        resp = await client.get("/api/profiles")
        assert resp.status_code == 200
        profiles = resp.json()
        assert any(p["label"] == "TestUser" for p in profiles)


@pytest.mark.asyncio
class TestAPIDoorStatus:
    @pytest.mark.skipif(
        True,
        reason="Requires running PostgreSQL with pgvector — run manually",
    )
    async def test_door_status(self, client):
        resp = await client.get("/api/door/status")
        assert resp.status_code == 200
        assert resp.json()["status"] in ("open", "closed")
