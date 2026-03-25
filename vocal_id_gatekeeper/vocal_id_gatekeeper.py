"""Vocal ID Gatekeeper — main Reflex application."""

import contextlib

import reflex as rx

# Import pages so they register via @rx.page decorators
from vocal_id_gatekeeper.pages import authenticate as _authenticate  # noqa: F401
from vocal_id_gatekeeper.pages import enroll as _enroll  # noqa: F401
from vocal_id_gatekeeper.pages import manage as _manage  # noqa: F401


@contextlib.asynccontextmanager
async def _db_lifespan():
    """Initialize DB schema on the app's own event loop (runs once before serving)."""
    from vocal_id_gatekeeper.db.session import init_db

    await init_db()
    yield


app = rx.App(
    theme=rx.theme(
        appearance="dark",
        accent_color="blue",
        radius="medium",
    ),
)
app.register_lifespan_task(_db_lifespan)
