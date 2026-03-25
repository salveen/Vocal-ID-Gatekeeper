"""State management for voice enrollment."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging

import numpy as np
import reflex as rx

from vocal_id_gatekeeper.config import settings

logger = logging.getLogger(__name__)


class EnrollState(rx.State):
    """Manages the voice enrollment flow: record N clips → encode → store."""

    label: str = ""
    recordings: list[str] = []  # base64 data-URL strings
    is_recording: bool = False
    is_processing: bool = False
    status_message: str = ""
    status_type: str = ""  # "success" | "error" | "info"
    profile_count: int = 0

    @rx.event
    async def on_page_load(self):
        """Fetch current profile count on page load."""
        from vocal_id_gatekeeper.db.session import async_session_factory
        from vocal_id_gatekeeper.db import repository

        async with async_session_factory() as session:
            self.profile_count = await repository.count_active_profiles(session)

    @rx.event
    async def start_recording(self):
        if self.is_recording:
            return
        if len(self.recordings) >= settings.enrollment_recordings:
            self.status_message = "All recordings captured. Click 'Enroll Voice' to proceed."
            self.status_type = "info"
            return
        self.is_recording = True
        self.status_message = f"Recording {len(self.recordings) + 1} of {settings.enrollment_recordings}... Speak now."
        self.status_type = "info"
        yield
        yield rx.call_script("startRecording()")

    @rx.event
    async def stop_recording(self):
        if not self.is_recording:
            return
        self.is_recording = False
        self.status_message = "Processing recording..."
        self.status_type = "info"
        yield
        yield rx.call_script(
            "stopRecording()",
            callback=EnrollState.on_recording_complete,
        )

    @rx.event
    async def on_recording_complete(self, audio_data: str):
        """Called by JS callback with base64 audio data URL."""
        if not audio_data:
            self.status_message = "Recording failed. Please try again."
            self.status_type = "error"
            return

        # Validate the audio
        from vocal_id_gatekeeper.core import audio_processor

        raw_bytes = _decode_data_url(audio_data)
        signal, error = await asyncio.to_thread(audio_processor.preprocess, raw_bytes)

        if error:
            self.status_message = error
            self.status_type = "error"
            return

        self.recordings.append(audio_data)
        count = len(self.recordings)
        remaining = settings.enrollment_recordings - count

        if remaining > 0:
            self.status_message = (
                f"Recording {count} captured! {remaining} more needed."
            )
            self.status_type = "success"
        else:
            self.status_message = (
                "All recordings captured! Click 'Enroll Voice' to save your voice profile."
            )
            self.status_type = "success"

    @rx.event
    async def enroll_voice(self):
        """Process all recordings, compute averaged embedding, save to DB."""
        if not self.label.strip():
            self.status_message = "Please enter a name for this voice profile."
            self.status_type = "error"
            return

        if len(self.recordings) < settings.enrollment_recordings:
            self.status_message = (
                f"Need {settings.enrollment_recordings} recordings, "
                f"only have {len(self.recordings)}."
            )
            self.status_type = "error"
            return

        self.is_processing = True
        self.status_message = "Processing voice profile..."
        self.status_type = "info"
        yield

        try:
            from vocal_id_gatekeeper.core import audio_processor, voice_encoder
            from vocal_id_gatekeeper.db import repository
            from vocal_id_gatekeeper.db.session import async_session_factory

            # Decode and preprocess all recordings
            signals = []
            all_bytes = bytearray()
            for rec in self.recordings:
                raw = _decode_data_url(rec)
                all_bytes.extend(raw)
                signal, error = await asyncio.to_thread(
                    audio_processor.preprocess, raw
                )
                if error:
                    self.status_message = f"Recording failed validation: {error}"
                    self.status_type = "error"
                    return
                signals.append(signal)

            # Compute averaged embedding
            embedding = await asyncio.to_thread(
                voice_encoder.encode_multiple, signals
            )
            audio_hash = hashlib.sha256(bytes(all_bytes)).hexdigest()

            # Store in database
            async with async_session_factory() as session:
                profile = await repository.add_profile(
                    session,
                    label=self.label.strip(),
                    embedding=embedding,
                    audio_hash=audio_hash,
                )

            self.status_message = f"Voice profile '{profile.label}' enrolled successfully!"
            self.status_type = "success"
            self.label = ""
            self.recordings = []
            self.profile_count += 1

        except ValueError as e:
            self.status_message = str(e)
            self.status_type = "error"
        except Exception:
            logger.exception("Enrollment failed")
            self.status_message = "An unexpected error occurred during enrollment."
            self.status_type = "error"
        finally:
            self.is_processing = False

    @rx.event
    def clear_recordings(self):
        self.recordings = []
        self.status_message = "Recordings cleared."
        self.status_type = "info"

    @rx.event
    def set_label(self, value: str):
        self.label = value


def _decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL to raw bytes."""
    # Format: "data:audio/webm;codecs=opus;base64,<data>"
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)
