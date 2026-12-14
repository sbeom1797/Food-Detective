
import json
import hashlib

from backend.storage.database import (

    database_session,

    utc_now
)


VALID_STATUSES = {

    "pending",

    "processing",

    "completed",

    "failed",

    "skipped"
}


class CommentConflictError(Exception):

    pass


class CommentNotFoundError(Exception):

    pass


class CommentStateError(Exception):

    pass


# ==================================================
# 1. Utility Functions
# ==================================================

def calculate_content_hash(comment):

    return hashlib.sha256(

        comment.encode("utf-8")

    ).hexdigest()


def deserialize_comment(row):

    if row is None:

        return None

    result = dict(row)

    result["citations"] = json.loads(

        result["citations"]
    )

    result["limitations"] = json.loads(

        result["limitations"]
    )

    # Internal hash is not part of public response.
    result.pop(
        "content_hash",
        None
    )

    return result


# ==================================================
# 2. Comment Registration
# ==================================================

def create_comment(

    comment_id,

    platform,

    comment,

    author=None,

    auto_reply_enabled=True,

    reply_tone="professional"
):

    comment_id = comment_id.strip()

    platform = platform.strip().lower()

    comment = comment.strip()

    if not comment_id or not platform or not comment:

        raise ValueError(
            "Invalid comment input."
        )

    content_hash = calculate_content_hash(
        comment
    )

    now = utc_now()

    initial_status = (

        "pending"

        if auto_reply_enabled

        else "skipped"
    )

    with database_session() as connection:

        connection.execute(
            "BEGIN IMMEDIATE"
        )

        existing = connection.execute(
            """
            SELECT *

            FROM comments

            WHERE comment_id = ?
            """,

            (comment_id,)
        ).fetchone()

        if existing is not None:

            if (

                existing["content_hash"]
                != content_hash

                or existing["platform"]
                != platform
            ):

                raise CommentConflictError(

                    "Comment ID already exists "
                    "with different content or platform."
                )

            return {

                "duplicate": True,

                "comment": deserialize_comment(
                    existing
                )
            }

        connection.execute(
            """
            INSERT INTO comments (

                comment_id,

                platform,

                author,

                comment,

                content_hash,

                status,

                reply_tone,

                created_at,

                updated_at,

                completed_at
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,

            (

                comment_id,

                platform,

                author,

                comment,

                content_hash,

                initial_status,

                reply_tone,

                now,

                now,

                now if initial_status == "skipped" else None
            )
        )

        row = connection.execute(
            """
            SELECT *

            FROM comments

            WHERE comment_id = ?
            """,

            (comment_id,)
        ).fetchone()

    return {

        "duplicate": False,

        "comment": deserialize_comment(row)
    }


# ==================================================
# 3. Retrieve Single Comment
# ==================================================

def get_comment(comment_id):

    with database_session() as connection:

        row = connection.execute(
            """
            SELECT *

            FROM comments

            WHERE comment_id = ?
            """,

            (comment_id,)
        ).fetchone()

    if row is None:

        raise CommentNotFoundError(
            "Comment not found."
        )

    return deserialize_comment(row)


# ==================================================
# 4. Retrieve Comment List
# ==================================================

def list_comments(

    status=None,

    platform=None,

    query=None,

    limit=20,

    offset=0
):

    if status is not None:

        if status not in VALID_STATUSES:

            raise ValueError(
                "Invalid comment status."
            )

    if (

        isinstance(limit, bool)

        or not isinstance(limit, int)

        or not 1 <= limit <= 100
    ):

        raise ValueError(
            "Invalid limit."
        )

    if (

        isinstance(offset, bool)

        or not isinstance(offset, int)

        or offset < 0
    ):

        raise ValueError(
            "Invalid offset."
        )

    conditions = []

    parameters = []

    if status:

        conditions.append(
            "status = ?"
        )

        parameters.append(status)

    if platform:

        conditions.append(
            "platform = ?"
        )

        parameters.append(
            platform.strip().lower()
        )

    if query and query.strip():

        search_term = query.strip()

        conditions.append(
            """
            (
                INSTR(comment, ?) > 0

                OR INSTR(COALESCE(author, ''), ?) > 0

                OR INSTR(COALESCE(reply, ''), ?) > 0

                OR INSTR(comment_id, ?) > 0
            )
            """
        )

        parameters.extend(
            [search_term] * 4
        )

    where_clause = (

        " WHERE " + " AND ".join(conditions)

        if conditions

        else ""
    )

    with database_session() as connection:

        connection.execute("BEGIN")

        total = connection.execute(

            "SELECT COUNT(*) FROM comments"

            + where_clause,

            parameters
        ).fetchone()[0]

        rows = connection.execute(

            "SELECT * FROM comments"

            + where_clause

            + " ORDER BY created_at DESC, id DESC"

            + " LIMIT ? OFFSET ?",

            parameters + [limit, offset]
        ).fetchall()

    results = [

        deserialize_comment(row)

        for row in rows
    ]

    return {

        "total": total,

        "limit": limit,

        "offset": offset,

        "returned_count": len(results),

        "results": results
    }


# ==================================================
# 5. Atomic Processing Claim
# ==================================================

def mark_processing(comment_id):

    with database_session() as connection:

        cursor = connection.execute(
            """
            UPDATE comments

            SET

                status = 'processing',

                updated_at = ?

            WHERE comment_id = ?

            AND status = 'pending'
            """,

            (

                utc_now(),

                comment_id
            )
        )

        claimed = cursor.rowcount == 1

    return claimed


# ==================================================
# 6. Mark Completed
# ==================================================

def mark_completed(

    comment_id,

    reply,

    intent=None,

    execution_type=None,

    citations=None,

    limitations=None,

    latency_ms=None
):

    if not isinstance(reply, str) or not reply.strip():

        raise ValueError(
            "Reply must not be empty."
        )

    now = utc_now()

    with database_session() as connection:

        cursor = connection.execute(
            """
            UPDATE comments

            SET

                status = 'completed',

                reply = ?,

                intent = ?,

                execution_type = ?,

                citations = ?,

                limitations = ?,

                latency_ms = ?,

                error_message = NULL,

                updated_at = ?,

                completed_at = ?

            WHERE comment_id = ?

            AND status = 'processing'
            """,

            (

                reply.strip(),

                intent,

                execution_type,

                json.dumps(

                    citations or [],

                    ensure_ascii=False
                ),

                json.dumps(

                    limitations or [],

                    ensure_ascii=False
                ),

                latency_ms,

                now,

                now,

                comment_id
            )
        )

        if cursor.rowcount != 1:

            raise CommentStateError(
                "Comment is not processing."
            )

    return get_comment(comment_id)


# ==================================================
# 7. Mark Failed
# ==================================================

def mark_failed(

    comment_id,

    error_message,

    latency_ms=None
):

    now = utc_now()

    with database_session() as connection:

        cursor = connection.execute(
            """
            UPDATE comments

            SET

                status = 'failed',

                error_message = ?,

                latency_ms = ?,

                updated_at = ?,

                completed_at = ?

            WHERE comment_id = ?

            AND status = 'processing'
            """,

            (

                str(error_message)[:500],

                latency_ms,

                now,

                now,

                comment_id
            )
        )

        if cursor.rowcount != 1:

            raise CommentStateError(
                "Comment is not processing."
            )

    return get_comment(comment_id)


# ==================================================
# 8. Retry Failed Comment
# ==================================================

def prepare_retry(

    comment_id,

    max_retries=2
):

    if (

        isinstance(max_retries, bool)

        or not isinstance(max_retries, int)

        or not 0 <= max_retries <= 3
    ):

        raise ValueError(
            "Invalid maximum retries."
        )

    with database_session() as connection:

        connection.execute(
            "BEGIN IMMEDIATE"
        )

        row = connection.execute(
            """
            SELECT *

            FROM comments

            WHERE comment_id = ?
            """,

            (comment_id,)
        ).fetchone()

        if row is None:

            raise CommentNotFoundError(
                "Comment not found."
            )

        if row["status"] != "failed":

            raise CommentStateError(

                "Only failed comments can be retried."
            )

        if row["retry_count"] >= max_retries:

            raise CommentStateError(

                "Maximum retry count exceeded."
            )

        connection.execute(
            """
            UPDATE comments

            SET

                status = 'pending',

                retry_count = retry_count + 1,

                error_message = NULL,

                reply = NULL,

                intent = NULL,

                execution_type = NULL,

                citations = '[]',

                limitations = '[]',

                latency_ms = NULL,

                completed_at = NULL,

                updated_at = ?

            WHERE comment_id = ?
            """,

            (

                utc_now(),

                comment_id
            )
        )

    return get_comment(comment_id)


# ==================================================
# 9. Comment Statistics
# ==================================================

def get_comment_statistics():

    with database_session() as connection:

        rows = connection.execute(
            """
            SELECT

                status,

                COUNT(*) AS count

            FROM comments

            GROUP BY status
            """
        ).fetchall()

    counts = {

        status: 0

        for status in sorted(VALID_STATUSES)
    }

    for row in rows:

        counts[row["status"]] = row["count"]

    total = sum(counts.values())

    processed = (

        counts["completed"]

        + counts["failed"]
    )

    return {

        "total": total,

        "status_counts": counts,

        "processed": processed,

        "success_rate": (

            counts["completed"] / processed

            if processed

            else None
        )
    }


# ==================================================
# 10. Recover Interrupted Processing
# ==================================================

def recover_interrupted_comments():

    now = utc_now()

    with database_session() as connection:

        cursor = connection.execute(
            """
            UPDATE comments

            SET

                status = 'failed',

                error_message = 'Processing interrupted by server shutdown.',

                updated_at = ?,

                completed_at = ?

            WHERE status IN (
                'pending',
                'processing'
            )
            """,

            (
                now,
                now
            )
        )

        recovered_count = cursor.rowcount

    return recovered_count
