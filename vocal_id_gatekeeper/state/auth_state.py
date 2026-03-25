"""State management for voice authentication."""

from __future__ import annotations

import asyncio
import base64
import logging

import reflex as rx

logger = logging.getLogger(__name__)


class AuthState(rx.State):
    """Manages the voice authentication flow: record → encode → compare → door."""

    is_recording: bool = False
    is_processing: bool = False
    result_granted: bool = False
    result_label: str = ""
    result_confidence: float = 0.0
    result_message: str = ""
    result_type: str = ""  # "success" | "error" | ""
    door_status: str = "closed"
    has_result: bool = False

    @rx.event
    async def start_auth_recording(self):
        if self.is_recording:
            return
        self.is_recording = True
        self.has_result = False
        self.result_message = "Speak now..."
        self.result_type = "info"
        yield
        yield rx.call_script("startRecording()")

    @rx.event
    async def stop_auth_recording(self):
        if not self.is_recording:
            return
        self.is_recording = False
        self.result_message = "Processing..."
        self.result_type = "info"
        yield
        yield rx.call_script(
            "stopRecording()",
            callback=AuthState.on_auth_recording_complete,
        )

    @rx.event
    async def on_auth_recording_complete(self, audio_data: str):
        """Process recorded audio and authenticate."""
        if not audio_data:
            self.result_message = "Recording failed. Please try again."
            self.result_type = "error"
            self.has_result = True
            return

        self.is_processing = True
        self.result_message = "Authenticating..."
        self.result_type = "info"
        yield

        try:
            from vocal_id_gatekeeper.core import audio_processor, voice_encoder
            from vocal_id_gatekeeper.core.similarity import authenticate
            from vocal_id_gatekeeper.core.door_controller import get_door_controller
            from vocal_id_gatekeeper.db import repository
            from vocal_id_gatekeeper.db.session import async_session_factory

            # Decode and preprocess
            raw_bytes = _decode_data_url(audio_data)
            signal, error = await asyncio.to_thread(
                audio_processor.preprocess, raw_bytes
            )

            if error:
                self.result_message = error
                self.result_type = "error"
                self.has_result = True
                return

            # Encode
            embedding = await asyncio.to_thread(voice_encoder.encode, signal)

            # Load profiles
            async with async_session_factory() as session:
                profiles = await repository.get_all_active_profiles(session)

                if not profiles:
                    self.result_message = "No voice profiles enrolled. Please enroll a voice first."
                    self.result_type = "error"
                    self.has_result = True
                    return

                profile_data = [
                    (p.id, p.label, p.embedding) for p in profiles
                ]

                # Authenticate
                import numpy as np
                result = authenticate(embedding, profile_data)

                # Log attempt
                await repository.log_auth_attempt(
                    session,
                    matched_profile_id=result.matched_profile_id,
                    similarity_score=result.cosine_similarity,
                    granted=result.granted,
                )

            self.result_granted = result.granted
            self.result_confidence = result.confidence_pct
            self.has_result = True

            if result.granted:
                self.result_label = result.matched_label or "Unknown"
                self.result_message = f"Welcome, {self.result_label}!"
                self.result_type = "success"

                # Open door
                door = get_door_controller()
                await door.open()
                self.door_status = "open"
            else:
                self.result_label = ""
                self.result_message = "Voice not recognized."
                self.result_type = "error"
                self.door_status = "closed"

        except Exception:
            logger.exception("Authentication failed")
            self.result_message = "An error occurred during authentication."
            self.result_type = "error"
            self.has_result = True
        finally:
            self.is_processing = False

    @rx.event
    async def check_door_status(self):
        from vocal_id_gatekeeper.core.door_controller import get_door_controller

        door = get_door_controller()
        status = await door.status()
        self.door_status = status.value


def _decode_data_url(data_url: str) -> bytes:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)
