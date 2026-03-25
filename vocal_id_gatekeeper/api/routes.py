"""FastAPI REST API for programmatic access to the Vocal ID system.

Mount this router on the Reflex app or run standalone with uvicorn.
Usage:
    uvicorn vocal_id_gatekeeper.api.routes:api_app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

api_app = FastAPI(
    title="Vocal ID Gatekeeper API",
    version="0.1.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class ProfileResponse(BaseModel):
    id: int
    label: str
    created_at: str
    is_active: bool


class EnrollResponse(BaseModel):
    id: int
    label: str
    message: str


class AuthResponse(BaseModel):
    granted: bool
    matched_label: str | None
    confidence: float
    cosine_distance: float
    door_status: str


class DoorStatusResponse(BaseModel):
    status: str


class MessageResponse(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


@api_app.on_event("startup")
async def startup():
    from vocal_id_gatekeeper.db.session import init_db

    await init_db()
    logger.info("API started, database initialized.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@api_app.post("/api/enroll", response_model=EnrollResponse)
async def enroll_voice(
    label: str = Form(..., min_length=1, max_length=100),
    audio: UploadFile = File(..., description="Audio file (WAV, WebM, OGG, etc.)"),
):
    """Enroll a new voice profile from a single audio recording.

    For better accuracy, use the web UI which collects 3 recordings.
    """
    from vocal_id_gatekeeper.core import audio_processor, voice_encoder
    from vocal_id_gatekeeper.db import repository
    from vocal_id_gatekeeper.db.session import async_session_factory

    content = await audio.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    # Process
    signal, error = audio_processor.preprocess(content)
    if error:
        raise HTTPException(status_code=422, detail=error)

    embedding = voice_encoder.encode(signal)
    audio_hash = hashlib.sha256(content).hexdigest()

    try:
        async with async_session_factory() as session:
            profile = await repository.add_profile(
                session, label=label.strip(), embedding=embedding, audio_hash=audio_hash
            )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    return EnrollResponse(
        id=profile.id,
        label=profile.label,
        message="Voice profile enrolled successfully.",
    )


@api_app.post("/api/authenticate", response_model=AuthResponse)
async def authenticate_voice(
    audio: UploadFile = File(..., description="Audio file to authenticate"),
):
    """Authenticate a speaker by comparing their voice against enrolled profiles."""
    from vocal_id_gatekeeper.core import audio_processor, voice_encoder
    from vocal_id_gatekeeper.core.similarity import authenticate
    from vocal_id_gatekeeper.core.door_controller import get_door_controller
    from vocal_id_gatekeeper.db import repository
    from vocal_id_gatekeeper.db.session import async_session_factory

    content = await audio.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    signal, error = audio_processor.preprocess(content)
    if error:
        raise HTTPException(status_code=422, detail=error)

    embedding = voice_encoder.encode(signal)

    async with async_session_factory() as session:
        profiles = await repository.get_all_active_profiles(session)
        if not profiles:
            raise HTTPException(status_code=404, detail="No voice profiles enrolled.")

        profile_data = [(p.id, p.label, p.embedding) for p in profiles]
        result = authenticate(embedding, profile_data)

        await repository.log_auth_attempt(
            session,
            matched_profile_id=result.matched_profile_id,
            similarity_score=result.cosine_similarity,
            granted=result.granted,
        )

    door = get_door_controller()
    if result.granted:
        await door.open()

    door_status = await door.status()

    return AuthResponse(
        granted=result.granted,
        matched_label=result.matched_label,
        confidence=result.confidence_pct,
        cosine_distance=result.cosine_distance,
        door_status=door_status.value,
    )


@api_app.get("/api/profiles", response_model=list[ProfileResponse])
async def list_profiles():
    """List all enrolled voice profiles (without embeddings)."""
    from vocal_id_gatekeeper.db import repository
    from vocal_id_gatekeeper.db.session import async_session_factory

    async with async_session_factory() as session:
        profiles = await repository.get_all_active_profiles(session)

    return [
        ProfileResponse(
            id=p.id,
            label=p.label,
            created_at=p.created_at.isoformat() if p.created_at else "",
            is_active=p.is_active,
        )
        for p in profiles
    ]


@api_app.delete("/api/profiles/{profile_id}", response_model=MessageResponse)
async def delete_profile(profile_id: int):
    """Delete a voice profile by ID."""
    from vocal_id_gatekeeper.db import repository
    from vocal_id_gatekeeper.db.session import async_session_factory

    async with async_session_factory() as session:
        deleted = await repository.delete_profile(session, profile_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Profile not found.")

    return MessageResponse(message="Profile deleted successfully.")


@api_app.get("/api/door/status", response_model=DoorStatusResponse)
async def door_status():
    """Get the current door lock status."""
    from vocal_id_gatekeeper.core.door_controller import get_door_controller

    door = get_door_controller()
    status = await door.status()
    return DoorStatusResponse(status=status.value)
