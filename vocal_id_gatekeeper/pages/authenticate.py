"""Authentication page — record voice and verify identity."""

import reflex as rx

from vocal_id_gatekeeper.state.auth_state import AuthState


def _result_card() -> rx.Component:
    """Show authentication result with visual feedback."""
    return rx.cond(
        AuthState.has_result,
        rx.card(
            rx.vstack(
                # Granted / Denied icon
                rx.cond(
                    AuthState.result_granted,
                    rx.vstack(
                        rx.icon("shield_check", size=48, color="green"),
                        rx.heading("ACCESS GRANTED", size="5", color="green"),
                        rx.text(AuthState.result_message, size="3"),
                        rx.text(
                            "Confidence: ",
                            AuthState.result_confidence.to(str),
                            "%",
                            size="2",
                            color="gray",
                        ),
                        rx.badge(
                            "Door: ",
                            AuthState.door_status.upper(),
                            color_scheme="green",
                            size="2",
                        ),
                        align="center",
                        spacing="2",
                    ),
                    rx.vstack(
                        rx.icon("shield_x", size=48, color="red"),
                        rx.heading("ACCESS DENIED", size="5", color="red"),
                        rx.text(AuthState.result_message, size="3"),
                        rx.text(
                            "Similarity: ",
                            AuthState.result_confidence.to(str),
                            "%",
                            size="2",
                            color="gray",
                        ),
                        align="center",
                        spacing="2",
                    ),
                ),
                width="100%",
                align="center",
                padding="4",
            ),
            width="100%",
        ),
    )


@rx.page(route="/", title="Vocal ID — Authenticate")
def authenticate_page() -> rx.Component:
    return rx.box(
        rx.script(src="/recorder.js"),
        rx.center(
            rx.vstack(
                # Header
                rx.vstack(
                    rx.icon("audio_lines", size=40, color="blue"),
                    rx.heading("Vocal ID Gatekeeper", size="7", trim="both"),
                    rx.text(
                        "Press the button and speak to authenticate.",
                        size="3",
                        color="gray",
                    ),
                    align="center",
                    spacing="2",
                ),

                rx.separator(width="100%"),

                # Recording controls
                rx.center(
                    rx.vstack(
                        rx.cond(
                            AuthState.is_recording,
                            rx.button(
                                rx.icon("square", size=20),
                                "Stop",
                                on_click=AuthState.stop_auth_recording,
                                color_scheme="red",
                                size="4",
                                radius="full",
                            ),
                            rx.button(
                                rx.icon("mic", size=20),
                                "Press & Speak",
                                on_click=AuthState.start_auth_recording,
                                color_scheme="blue",
                                size="4",
                                radius="full",
                                disabled=AuthState.is_processing,
                                loading=AuthState.is_processing,
                            ),
                        ),
                        rx.cond(
                            AuthState.is_recording,
                            rx.badge("Recording...", color_scheme="red", variant="soft", size="2"),
                        ),
                        align="center",
                        spacing="3",
                    ),
                    width="100%",
                ),

                # Result
                _result_card(),

                # Status text (during processing)
                rx.cond(
                    AuthState.is_processing,
                    rx.hstack(
                        rx.spinner(size="2"),
                        rx.text(AuthState.result_message, size="2", color="gray"),
                        spacing="2",
                    ),
                ),

                # Navigation
                rx.separator(width="100%"),
                rx.hstack(
                    rx.link("Enroll New Voice →", href="/enroll", size="2"),
                    rx.link("Manage Profiles →", href="/manage", size="2"),
                    spacing="4",
                ),

                spacing="5",
                width="100%",
                max_width="480px",
                padding="8",
                align="center",
            ),
            width="100%",
            min_height="100vh",
            padding_y="8",
        ),
    )
