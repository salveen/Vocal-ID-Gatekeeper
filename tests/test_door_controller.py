"""Tests for the door controller."""

from __future__ import annotations

import asyncio
import pytest

from vocal_id_gatekeeper.core.door_controller import (
    DoorStatus,
    SimulatedDoorController,
)


@pytest.mark.asyncio
class TestSimulatedDoorController:
    async def test_initial_status_closed(self):
        door = SimulatedDoorController(auto_close_sec=10.0)
        assert await door.status() == DoorStatus.CLOSED

    async def test_open(self):
        door = SimulatedDoorController(auto_close_sec=10.0)
        await door.open()
        assert await door.status() == DoorStatus.OPEN

    async def test_close(self):
        door = SimulatedDoorController(auto_close_sec=10.0)
        await door.open()
        await door.close()
        assert await door.status() == DoorStatus.CLOSED

    async def test_auto_close(self):
        door = SimulatedDoorController(auto_close_sec=0.1)
        await door.open()
        assert await door.status() == DoorStatus.OPEN
        await asyncio.sleep(0.3)
        assert await door.status() == DoorStatus.CLOSED

    async def test_status_enum_values(self):
        assert DoorStatus.OPEN == "open"
        assert DoorStatus.CLOSED == "closed"
        assert DoorStatus.ERROR == "error"
