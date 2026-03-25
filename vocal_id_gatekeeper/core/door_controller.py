"""Pluggable door controller interface with simulated implementation."""

from __future__ import annotations

import asyncio
import enum
import logging
from abc import ABC, abstractmethod

from vocal_id_gatekeeper.config import settings

logger = logging.getLogger(__name__)


class DoorStatus(str, enum.Enum):
    OPEN = "open"
    CLOSED = "closed"
    ERROR = "error"


class DoorController(ABC):
    """Abstract interface for a door lock controller.

    Implement this for your hardware: GPIO relay, MQTT broker, REST webhook, etc.
    """

    @abstractmethod
    async def open(self) -> None:
        """Unlock / open the door."""

    @abstractmethod
    async def close(self) -> None:
        """Lock / close the door."""

    @abstractmethod
    async def status(self) -> DoorStatus:
        """Return the current door status."""


class SimulatedDoorController(DoorController):
    """In-memory simulated door for development and testing."""

    def __init__(self, auto_close_sec: float | None = None) -> None:
        self._status = DoorStatus.CLOSED
        self._auto_close_sec = auto_close_sec or settings.door_auto_close_sec
        self._close_task: asyncio.Task | None = None

    async def open(self) -> None:
        self._status = DoorStatus.OPEN
        logger.info("🔓 Door OPENED (simulated)")

        # Cancel any pending auto-close
        if self._close_task and not self._close_task.done():
            self._close_task.cancel()

        # Schedule auto-close
        self._close_task = asyncio.create_task(self._auto_close())

    async def close(self) -> None:
        self._status = DoorStatus.CLOSED
        logger.info("🔒 Door CLOSED (simulated)")

    async def status(self) -> DoorStatus:
        return self._status

    async def _auto_close(self) -> None:
        await asyncio.sleep(self._auto_close_sec)
        if self._status == DoorStatus.OPEN:
            await self.close()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_controller: DoorController | None = None


def get_door_controller() -> DoorController:
    """Return the singleton door controller instance based on config."""
    global _controller
    if _controller is not None:
        return _controller

    ctrl_type = settings.door_controller_type
    if ctrl_type == "simulated":
        _controller = SimulatedDoorController()
    else:
        raise ValueError(
            f"Unknown door_controller_type: {ctrl_type!r}. "
            "Supported: 'simulated'. Implement DoorController for your hardware."
        )
    return _controller
