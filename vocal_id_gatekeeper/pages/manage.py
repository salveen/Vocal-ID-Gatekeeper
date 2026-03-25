"""Management page — view and delete enrolled voice profiles."""

import reflex as rx

from vocal_id_gatekeeper.state.manage_state import ManageState


def _profile_row(profile: rx.Var) -> rx.Component:
    """Render a single profile row."""
    return rx.card(
        rx.hstack(
            rx.vstack(
                rx.text(profile.label, weight="bold", size="3"),
                rx.text(profile.created_at, size="1", color="gray"),
                spacing="1",
            ),
            rx.spacer(),
            rx.cond(
                ManageState.confirm_delete_id == profile.id,
                rx.hstack(
                    rx.text("Delete?", size="2", color="red"),
                    rx.button(
                        "Yes",
                        on_click=ManageState.confirm_delete,
                        color_scheme="red",
                        size="1",
                    ),
                    rx.button(
                        "No",
                        on_click=ManageState.cancel_delete,
                        variant="outline",
                        size="1",
                    ),
                    spacing="2",
                ),
                rx.icon_button(
                    rx.icon("trash_2", size=16),
                    on_click=ManageState.request_delete(profile.id),
                    variant="ghost",
                    color_scheme="red",
                    size="2",
                ),
            ),
            width="100%",
            align="center",
        ),
        width="100%",
    )


def _status_banner() -> rx.Component:
    return rx.cond(
        ManageState.status_message != "",
        rx.callout(
            ManageState.status_message,
            icon=rx.cond(
                ManageState.status_type == "success",
                "check",
                "alert_triangle",
            ),
            color_scheme=rx.cond(
                ManageState.status_type == "success",
                "green",
                "red",
            ),
            width="100%",
        ),
    )


@rx.page(route="/manage", title="Manage Profiles", on_load=ManageState.load_profiles)
def manage_page() -> rx.Component:
    return rx.center(
        rx.vstack(
            # Header
            rx.heading("Manage Voice Profiles", size="7", trim="both"),
            rx.hstack(
                rx.badge(
                    "Enrolled: ",
                    ManageState.profile_count.to(str),
                    " / ",
                    ManageState.max_profiles.to(str),
                    color_scheme=rx.cond(
                        ManageState.profile_count >= ManageState.max_profiles,
                        "red",
                        "blue",
                    ),
                    size="2",
                ),
                spacing="2",
            ),

            rx.separator(width="100%"),

            # Status
            _status_banner(),

            # Profile list
            rx.cond(
                ManageState.profile_count > 0,
                rx.vstack(
                    rx.foreach(ManageState.profiles, _profile_row),
                    width="100%",
                    spacing="3",
                ),
                rx.callout(
                    "No voice profiles enrolled yet.",
                    icon="info",
                    color_scheme="gray",
                    width="100%",
                ),
            ),

            # Actions
            rx.separator(width="100%"),
            rx.hstack(
                rx.link(
                    rx.button("+ Enroll New Voice", color_scheme="green", size="3"),
                    href="/enroll",
                ),
                rx.link("← Authenticate", href="/", size="2"),
                spacing="4",
                align="center",
            ),

            spacing="5",
            width="100%",
            max_width="480px",
            padding="8",
        ),
        width="100%",
        min_height="100vh",
        padding_y="8",
    )
