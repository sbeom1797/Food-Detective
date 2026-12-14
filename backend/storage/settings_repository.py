
from backend.storage.database import (

    database_session,

    utc_now
)


VALID_REPLY_TONES = {

    "professional",

    "friendly",

    "concise"
}


# ==================================================
# 1. Retrieve Current Settings
# ==================================================

def get_settings():

    with database_session() as connection:

        row = connection.execute(
            """
            SELECT

                auto_reply_enabled,

                reply_tone,

                max_retries,

                updated_at

            FROM settings

            WHERE id = 1
            """
        ).fetchone()

    if row is None:

        raise RuntimeError(

            "System settings are not initialized."
        )

    return {

        "auto_reply_enabled":
            bool(row["auto_reply_enabled"]),

        "reply_tone":
            row["reply_tone"],

        "max_retries":
            row["max_retries"],

        "updated_at":
            row["updated_at"]
    }


# ==================================================
# 2. Update System Settings
# ==================================================

def update_settings(

    auto_reply_enabled=None,

    reply_tone=None,

    max_retries=None
):

    updates = []

    parameters = []


    # ==============================================
    # Auto Reply
    # ==============================================

    if auto_reply_enabled is not None:

        if not isinstance(
            auto_reply_enabled,
            bool
        ):

            raise ValueError(
                "Auto reply setting must be boolean."
            )

        updates.append(
            "auto_reply_enabled = ?"
        )

        parameters.append(

            int(auto_reply_enabled)
        )


    # ==============================================
    # Reply Tone
    # ==============================================

    if reply_tone is not None:

        if reply_tone not in VALID_REPLY_TONES:

            raise ValueError(
                "Unsupported reply tone."
            )

        updates.append(
            "reply_tone = ?"
        )

        parameters.append(reply_tone)


    # ==============================================
    # Maximum Retries
    # ==============================================

    if max_retries is not None:

        if (

            isinstance(max_retries, bool)

            or not isinstance(max_retries, int)

            or not 0 <= max_retries <= 3
        ):

            raise ValueError(
                "Max retries must be between 0 and 3."
            )

        updates.append(
            "max_retries = ?"
        )

        parameters.append(max_retries)


    # ==============================================
    # Apply Changes
    # ==============================================

    if not updates:

        return get_settings()

    updates.append(
        "updated_at = ?"
    )

    parameters.append(
        utc_now()
    )

    with database_session() as connection:

        cursor = connection.execute(

            "UPDATE settings SET "

            + ", ".join(updates)

            + " WHERE id = 1",

            parameters
        )

        if cursor.rowcount != 1:

            raise RuntimeError(

                "System settings are not initialized."
            )

    return get_settings()
