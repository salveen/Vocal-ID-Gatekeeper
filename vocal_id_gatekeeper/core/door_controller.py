"""Simulated door controller for the voice authentication system."""

from __future__ import annotations

import asyncio
import enum
import logging

from vocal_id_gatekeeper.config import settings

logger = logging.getLogger(__name__)


class DoorStatus(str, enum.Enum):
    OPEN = "open"
    CLOSED = "closed"


class SimulatedDoorController:
    """In-memory simulated door for development and testing."""

    def __init__(self) -> None:
        self._status = DoorStatus.CLOSED
        self._close_task: asyncio.Task | None = None

    async def open(self) -> None:
        self._status = DoorStatus.OPEN
        logger.info("Door OPENED (simulated)")
        if self._close_task and not self._close_task.done():
            self._close_task.cancel()
        self._close_task = asyncio.create_task(self._auto_close())

    async def close(self) -> None:
        self._status = DoorStatus.CLOSED
        logger.info("Door CLOSED (simulated)")

    async def status(self) -> DoorStatus:
        return self._status

    async def _auto_close(self) -> None:
        await asyncio.sleep(settings.door_auto_close_sec)
        if self._status == DoorStatus.OPEN:
            await self.close()


_controller: SimulatedDoorController | None = None


def get_door_controller() -> SimulatedDoorController:
    global _controller
    if _controller is None:
        _controller = SimulatedDoorController()
    return _controller
