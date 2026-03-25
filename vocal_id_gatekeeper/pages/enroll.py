"""Enrollment page — record voice samples and enroll a new voice profile."""

import reflex as rx

from vocal_id_gatekeeper.config import settings
from vocal_id_gatekeeper.state.enroll_state import EnrollState


def _recording_indicator(index: int) -> rx.Component:
    """Show a checkmark or pending indicator for a recording slot."""
    return rx.cond(
        EnrollState.recordings.length() > index,
        rx.hstack(
            rx.icon("circle_check_big", color="green", size=18),
            rx.text(f"Recording {index + 1} captured", size="2"),
            spacing="2",
        ),
        rx.hstack(
            rx.icon("circle", color="gray", size=18),
            rx.text(f"Recording {index + 1} pending", size="2", color="gray"),
            spacing="2",
        ),
    )


def _status_banner() -> rx.Component:
    """Show status message with appropriate styling."""
    return rx.cond(
        EnrollState.status_message != "",
        rx.callout(
            EnrollState.status_message,
            icon=rx.cond(
                EnrollState.status_type == "success",
                "check",
                rx.cond(
                    EnrollState.status_type == "error",
                    "alert_triangle",
                    "info",
                ),
            ),
            color_scheme=rx.cond(
                EnrollState.status_type == "success",
                "green",
                rx.cond(
                    EnrollState.status_type == "error",
                    "red",
                    "blue",
                ),
            ),
            width="100%",
        ),
    )


@rx.page(route="/enroll", title="Enroll Voice", on_load=EnrollState.on_page_load)
def enroll_page() -> rx.Component:
    return rx.box(
        rx.script(src="/recorder.js"),
        rx.center(
            rx.vstack(
                # Header
                rx.heading("Enroll Voice", size="7", trim="both"),
                rx.text(
                    "Record your voice to create a new profile. "
                    f"{settings.enrollment_recordings} recordings are required.",
                    size="3",
                    color="gray",
                ),
                rx.separator(width="100%"),

                # Slot indicator
                rx.hstack(
                    rx.badge(
                        rx.text(
                            f"Profiles: ",
                            EnrollState.profile_count,
                            f" / {settings.max_voice_profiles}",
                        ),
                        color_scheme=rx.cond(
                            EnrollState.profile_count >= settings.max_voice_profiles,
                            "red",
                            "blue",
                        ),
                        size="2",
                    ),
                    spacing="2",
                ),

                # Name input
                rx.vstack(
                    rx.text("Name", weight="bold", size="2"),
                    rx.input(
                        placeholder="Enter a name for this voice profile",
                        value=EnrollState.label,
                        on_change=EnrollState.set_label,
                        width="100%",
                        size="3",
                    ),
                    width="100%",
                    spacing="1",
                ),

                # Recording controls
                rx.vstack(
                    rx.text("Voice Recordings", weight="bold", size="2"),
                    rx.hstack(
                        rx.cond(
                            EnrollState.is_recording,
                            rx.button(
                                rx.icon("square", size=16),
                                "Stop Recording",
                                on_click=EnrollState.stop_recording,
                                color_scheme="red",
                                size="3",
                                loading=False,
                            ),
                            rx.button(
                                rx.icon("mic", size=16),
                                "Start Recording",
                                on_click=EnrollState.start_recording,
                                color_scheme="blue",
                                size="3",
                                disabled=EnrollState.recordings.length()
                                >= settings.enrollment_recordings,
                            ),
                        ),
                        rx.cond(
                            EnrollState.recordings.length() > 0,
                            rx.button(
                                "Clear All",
                                on_click=EnrollState.clear_recordings,
                                variant="outline",
                                size="3",
                            ),
                        ),
                        spacing="3",
                    ),
                    # Recording indicators
                    *[_recording_indicator(i) for i in range(settings.enrollment_recordings)],
                    width="100%",
                    spacing="2",
                ),

                # Status
                _status_banner(),

                # Enroll button
                rx.button(
                    "Enroll Voice",
                    on_click=EnrollState.enroll_voice,
                    size="3",
                    width="100%",
                    disabled=(
                        (EnrollState.recordings.length() < settings.enrollment_recordings)
                        | EnrollState.is_processing
                        | (EnrollState.label == "")
                    ),
                    loading=EnrollState.is_processing,
                    color_scheme="green",
                ),

                # Navigation
                rx.separator(width="100%"),
                rx.hstack(
                    rx.link("← Authenticate", href="/", size="2"),
                    rx.link("Manage Profiles →", href="/manage", size="2"),
                    spacing="4",
                ),

                spacing="5",
                width="100%",
                max_width="480px",
                padding="8",
            ),
            width="100%",
            min_height="100vh",
            padding_y="8",
        ),
    )
