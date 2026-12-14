
from concurrent.futures import ThreadPoolExecutor

from backend.core.rate_limiter import (

    RateLimitRule,

    SlidingWindowRateLimiter
)


class FakeClock:

    def __init__(self):

        self.current_time = 0.0

    def __call__(self):

        return self.current_time

    def advance(self, seconds):

        self.current_time += seconds


def test_rate_limiter():

    print("=" * 70)

    print(
        "FOOD DETECTIVE - RATE LIMITER TEST"
    )

    print("=" * 70)


    # ==============================================
    # 1. Basic Request Allowance
    # ==============================================

    clock = FakeClock()

    limiter = SlidingWindowRateLimiter(
        clock=clock
    )

    rule = RateLimitRule(

        key="user:1",

        limit=3,

        window_seconds=60
    )

    for _ in range(3):

        assert limiter.check(
            [rule]
        ).allowed

    print("01. Request Allowance: PASS")


    # ==============================================
    # 2. Excess Request Rejection
    # ==============================================

    decision = limiter.check(
        [rule]
    )

    assert decision.allowed is False

    assert decision.retry_after == 60

    print("02. Excess Request Rejection: PASS")


    # ==============================================
    # 3. Retry-After Calculation
    # ==============================================

    clock.advance(15)

    decision = limiter.check(
        [rule]
    )

    assert decision.allowed is False

    assert decision.retry_after == 45

    print("03. Retry-After Calculation: PASS")


    # ==============================================
    # 4. Window Expiration
    # ==============================================

    clock.advance(45)

    assert limiter.check(
        [rule]
    ).allowed

    print("04. Window Expiration: PASS")


    # ==============================================
    # 5. Client Isolation
    # ==============================================

    other_rule = RateLimitRule(

        key="user:2",

        limit=1,

        window_seconds=60
    )

    assert limiter.check(
        [other_rule]
    ).allowed

    assert not limiter.check(
        [other_rule]
    ).allowed

    assert limiter.check(
        [rule]
    ).allowed

    print("05. Client Isolation: PASS")


    # ==============================================
    # 6. Global AI Limit
    # ==============================================

    limiter.reset()

    global_rule = RateLimitRule(

        key="global:ai",

        limit=2,

        window_seconds=60
    )

    first = RateLimitRule(

        key="first_user",

        limit=5,

        window_seconds=60
    )

    second = RateLimitRule(

        key="second_user",

        limit=5,

        window_seconds=60
    )

    assert limiter.check(
        [first, global_rule]
    ).allowed

    assert limiter.check(
        [second, global_rule]
    ).allowed

    assert not limiter.check(
        [first, global_rule]
    ).allowed

    print("06. Global Limit: PASS")


    # ==============================================
    # 7. Atomic Multi-Rule Rejection
    # ==============================================

    third = RateLimitRule(

        key="third_user",

        limit=1,

        window_seconds=60
    )

    assert not limiter.check(
        [third, global_rule]
    ).allowed

    assert limiter.check(
        [third]
    ).allowed

    print("07. Atomic Multi-Rule Validation: PASS")


    # ==============================================
    # 8. Concurrent Request Protection
    # ==============================================

    limiter.reset()

    concurrent_rule = RateLimitRule(

        key="concurrent",

        limit=10,

        window_seconds=60
    )

    def execute(_):

        return limiter.check(
            [concurrent_rule]
        ).allowed

    with ThreadPoolExecutor(
        max_workers=20
    ) as executor:

        results = list(

            executor.map(
                execute,
                range(100)
            )
        )

    assert sum(results) == 10

    print("08. Concurrent Request Protection: PASS")


    # ==============================================
    # 9. Memory Capacity Protection
    # ==============================================

    small_limiter = SlidingWindowRateLimiter(

        max_keys=2,

        clock=clock
    )

    for key in ["a", "b"]:

        assert small_limiter.check([

            RateLimitRule(
                key,
                1,
                60
            )

        ]).allowed

    decision = small_limiter.check([

        RateLimitRule(
            "c",
            1,
            60
        )
    ])

    assert decision.allowed is False

    assert decision.blocked_rule == "capacity"

    print("09. Memory Capacity Protection: PASS")


    # ==============================================
    # 10. Expired Bucket Cleanup
    # ==============================================

    clock.advance(60)

    assert small_limiter.check([

        RateLimitRule(
            "c",
            1,
            60
        )

    ]).allowed

    stats = small_limiter.get_statistics()

    assert stats["active_keys"] == 1

    print("10. Expired Bucket Cleanup: PASS")


    # ==============================================
    # 11. Multiple Time Windows
    # ==============================================

    limiter.reset()

    minute_rule = RateLimitRule(

        "minute",

        2,

        60
    )

    hour_rule = RateLimitRule(

        "hour",

        3,

        3600
    )

    rules = [
        minute_rule,
        hour_rule
    ]

    assert limiter.check(rules).allowed

    assert limiter.check(rules).allowed

    assert not limiter.check(rules).allowed

    clock.advance(60)

    assert limiter.check(rules).allowed

    decision = limiter.check(rules)

    assert not decision.allowed

    assert decision.blocked_rule == "hour"

    assert decision.retry_after == 3540

    print("11. Multiple Time Windows: PASS")


    # ==============================================
    # 12. Reset
    # ==============================================

    limiter.reset()

    assert limiter.get_statistics()[
        "active_keys"
    ] == 0

    assert limiter.check(rules).allowed

    print("12. Rate Limiter Reset: PASS")


    print("\n" + "=" * 70)

    print("Passed Tests: 12/12")

    print("Concurrent Test Requests: 100")

    print("Concurrent Allowed Requests: 10")

    print("Additional Gemini API Requests: 0")

    print("RATE LIMITER UNIT TEST: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_rate_limiter()
