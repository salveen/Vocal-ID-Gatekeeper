"""State management for voice profile management."""

from __future__ import annotations

import logging

import reflex as rx
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ProfileItem(BaseModel):
    """Serializable profile data for the UI."""

    id: int = 0
    label: str = ""
    created_at: str = ""


class ManageState(rx.State):
    """Manages listing and deleting voice profiles."""

    profiles: list[ProfileItem] = []
    profile_count: int = 0
    max_profiles: int = 5
    status_message: str = ""
    status_type: str = ""
    confirm_delete_id: int = 0

    @rx.event
    async def load_profiles(self):
        from vocal_id_gatekeeper.db import repository
        from vocal_id_gatekeeper.db.session import async_session_factory
        from vocal_id_gatekeeper.config import settings

        self.max_profiles = settings.max_voice_profiles

        async with async_session_factory() as session:
            db_profiles = await repository.get_all_active_profiles(session)

        self.profiles = [
            ProfileItem(
                id=p.id,
                label=p.label,
                created_at=p.created_at.strftime("%Y-%m-%d %H:%M") if p.created_at else "",
            )
            for p in db_profiles
        ]
        self.profile_count = len(self.profiles)

    @rx.event
    def request_delete(self, profile_id: int):
        self.confirm_delete_id = profile_id

    @rx.event
    def cancel_delete(self):
        self.confirm_delete_id = 0

    @rx.event
    async def confirm_delete(self):
        if self.confirm_delete_id == 0:
            return

        from vocal_id_gatekeeper.db import repository
        from vocal_id_gatekeeper.db.session import async_session_factory

        try:
            async with async_session_factory() as session:
                deleted = await repository.delete_profile(session, self.confirm_delete_id)

            if deleted:
                self.status_message = "Voice profile deleted."
                self.status_type = "success"
            else:
                self.status_message = "Profile not found."
                self.status_type = "error"
        except Exception:
            logger.exception("Delete failed")
            self.status_message = "Failed to delete profile."
            self.status_type = "error"
        finally:
            self.confirm_delete_id = 0

        # Reload
        yield ManageState.load_profiles
