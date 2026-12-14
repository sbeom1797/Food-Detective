
from unittest.mock import patch

from frontend.api_client import (

    comment_auth_headers,

    encode_comment_id,

    submit_comment,

    get_comments,

    get_comment_detail,

    get_comment_statistics,

    retry_comment,

    get_system_settings,

    update_system_settings,

    get_openapi_schema
)


MOCK_TARGET = (
    "frontend.api_client.api_request"
)

TEST_TOKEN = "local-test-token"


def test_comment_api_client():

    print("=" * 70)

    print(
        "FOOD DETECTIVE - "
        "COMMENT API CLIENT TEST"
    )

    print("=" * 70)


    # 1. Authentication Header

    assert comment_auth_headers(
        TEST_TOKEN
    ) == {

        "X-Webhook-Token":
            TEST_TOKEN
    }

    print("01. Authentication Header: PASS")


    # 2. Empty Token Rejection

    try:

        comment_auth_headers(" ")

        raise AssertionError(
            "Empty token accepted."
        )

    except ValueError:

        print("02. Empty Token Rejection: PASS")


    # 3. Comment ID Encoding

    assert encode_comment_id(
        "test id"
    ) == "test%20id"

    print("03. Comment ID Encoding: PASS")


    # 4. Submit Comment

    with patch(MOCK_TARGET) as request:

        submit_comment(

            comment_id="TEST_001",

            comment="Banana nutrition",

            token=TEST_TOKEN,

            platform="local",

            author="test_user"
        )

        args = request.call_args.args

        kwargs = request.call_args.kwargs

        assert args == (
            "POST",
            "/webhook/comment"
        )

        assert kwargs["json_body"] == {

            "comment_id": "TEST_001",

            "comment": "Banana nutrition",

            "platform": "local",

            "author": "test_user"
        }

        assert kwargs["headers"] == {

            "X-Webhook-Token":
                TEST_TOKEN
        }

    print("04. Comment Submission: PASS")


    # 5. Comment History Filters

    with patch(MOCK_TARGET) as request:

        get_comments(

            token=TEST_TOKEN,

            status="completed",

            query="banana",

            limit=10,

            offset=20
        )

        assert request.call_args.args == (

            "GET",

            "/api/comments"
        )

        params = request.call_args.kwargs[
            "params"
        ]

        assert params == {

            "status": "completed",

            "query": "banana",

            "limit": 10,

            "offset": 20
        }

    print("05. History Filters: PASS")


    # 6. Comment Detail

    with patch(MOCK_TARGET) as request:

        get_comment_detail(

            "TEST_001",

            TEST_TOKEN
        )

        assert request.call_args.args == (

            "GET",

            "/api/comments/TEST_001"
        )

    print("06. Comment Detail: PASS")


    # 7. Comment Statistics

    with patch(MOCK_TARGET) as request:

        get_comment_statistics(
            TEST_TOKEN
        )

        assert request.call_args.args == (

            "GET",

            "/api/comments/statistics"
        )

    print("07. Comment Statistics: PASS")


    # 8. Manual Retry

    with patch(MOCK_TARGET) as request:

        retry_comment(

            "TEST_001",

            TEST_TOKEN
        )

        assert request.call_args.args == (

            "POST",

            "/api/comments/TEST_001/retry"
        )

    print("08. Manual Retry: PASS")


    # 9. Retrieve Settings

    with patch(MOCK_TARGET) as request:

        get_system_settings(
            TEST_TOKEN
        )

        assert request.call_args.args == (

            "GET",

            "/api/settings"
        )

    print("09. Settings Retrieval: PASS")


    # 10. Update Settings

    with patch(MOCK_TARGET) as request:

        update_system_settings(

            token=TEST_TOKEN,

            auto_reply_enabled=False,

            reply_tone="friendly",

            max_retries=0
        )

        assert request.call_args.args == (

            "PATCH",

            "/api/settings"
        )

        payload = request.call_args.kwargs[
            "json_body"
        ]

        assert payload == {

            "auto_reply_enabled": False,

            "reply_tone": "friendly",

            "max_retries": 0
        }

    print("10. Settings Update: PASS")


    # 11. Partial Settings Update

    with patch(MOCK_TARGET) as request:

        update_system_settings(

            token=TEST_TOKEN,

            reply_tone="concise"
        )

        assert request.call_args.kwargs[
            "json_body"
        ] == {

            "reply_tone": "concise"
        }

    print("11. Partial Settings Update: PASS")


    # 12. OpenAPI Schema

    with patch(MOCK_TARGET) as request:

        get_openapi_schema()

        assert request.call_args.args == (

            "GET",

            "/openapi.json"
        )

    print("12. OpenAPI Schema: PASS")


    print("\n" + "=" * 70)

    print("Passed Tests: 12/12")

    print("Actual HTTP Requests: 0")

    print("Additional Gemini API Requests: 0")

    print("COMMENT API CLIENT: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_comment_api_client()
