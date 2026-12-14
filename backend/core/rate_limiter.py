
import math
import time

from collections import deque
from dataclasses import dataclass
from threading import RLock


# ==================================================
# 1. Rate Limit Rule
# ==================================================

@dataclass(frozen=True)
class RateLimitRule:

    key: str

    limit: int

    window_seconds: float

    def __post_init__(self):

        if not isinstance(self.key, str):

            raise ValueError(
                "Rate limit key must be a string."
            )

        if not self.key:

            raise ValueError(
                "Rate limit key must not be empty."
            )

        if (
            isinstance(self.limit, bool)
            or not isinstance(self.limit, int)
            or self.limit <= 0
        ):

            raise ValueError(
                "Rate limit must be a positive integer."
            )

        if (
            not math.isfinite(self.window_seconds)
            or self.window_seconds <= 0
        ):

            raise ValueError(
                "Window must be positive and finite."
            )


# ==================================================
# 2. Rate Limit Decision
# ==================================================

@dataclass(frozen=True)
class RateLimitDecision:

    allowed: bool

    retry_after: int = 0

    blocked_rule: str | None = None


# ==================================================
# 3. Sliding Window Rate Limiter
# ==================================================

class SlidingWindowRateLimiter:

    def __init__(
        self,
        max_keys=10000,
        cleanup_interval=60,
        clock=time.monotonic
    ):

        if max_keys < 1:

            raise ValueError(
                "max_keys must be positive."
            )

        if cleanup_interval <= 0:

            raise ValueError(
                "cleanup_interval must be positive."
            )

        self._max_keys = max_keys

        self._cleanup_interval = cleanup_interval

        self._clock = clock

        self._lock = RLock()

        self._buckets = {}

        self._last_cleanup = clock()


    # ==============================================
    # Remove Expired Requests
    # ==============================================

    def _prune(
        self,
        timestamps,
        now,
        window_seconds
    ):

        cutoff = now - window_seconds

        while timestamps and timestamps[0] <= cutoff:

            timestamps.popleft()


    # ==============================================
    # Cleanup Unused Buckets
    # ==============================================

    def _cleanup(self, now):

        expired_keys = []

        for key, bucket in self._buckets.items():

            self._prune(

                bucket["timestamps"],

                now,

                bucket["window_seconds"]
            )

            if not bucket["timestamps"]:

                expired_keys.append(key)

        for key in expired_keys:

            del self._buckets[key]

        self._last_cleanup = now


    # ==============================================
    # Atomic Request Validation
    # ==============================================

    def check(self, rules):

        rules = tuple(rules)

        if not rules:

            return RateLimitDecision(
                allowed=True
            )

        keys = [
            rule.key
            for rule in rules
        ]

        if len(keys) != len(set(keys)):

            raise ValueError(
                "Duplicate rate limit rules."
            )

        with self._lock:

            now = self._clock()

            if (
                now - self._last_cleanup
                >= self._cleanup_interval
            ):

                self._cleanup(now)

            blocked = []

            # ======================================
            # Check All Applicable Rules
            # ======================================

            for rule in rules:

                bucket = self._buckets.get(
                    rule.key
                )

                if bucket is None:

                    continue

                if (
                    bucket["window_seconds"]
                    != rule.window_seconds
                ):

                    raise ValueError(
                        "Rate limit window mismatch."
                    )

                timestamps = bucket["timestamps"]

                self._prune(

                    timestamps,

                    now,

                    rule.window_seconds
                )

                if len(timestamps) >= rule.limit:

                    release_index = (
                        len(timestamps)
                        - rule.limit
                    )

                    available_at = (

                        timestamps[release_index]

                        + rule.window_seconds
                    )

                    retry_after = max(

                        1,

                        math.ceil(
                            available_at - now
                        )
                    )

                    blocked.append((
                        retry_after,
                        rule.key
                    ))


            # ======================================
            # Reject Without Consuming Other Limits
            # ======================================

            if blocked:

                retry_after, blocked_rule = max(
                    blocked
                )

                return RateLimitDecision(

                    allowed=False,

                    retry_after=retry_after,

                    blocked_rule=blocked_rule
                )


            # ======================================
            # Memory Protection
            # ======================================

            new_keys = sum(

                rule.key not in self._buckets

                for rule in rules
            )

            if (
                len(self._buckets) + new_keys
                > self._max_keys
            ):

                self._cleanup(now)

                new_keys = sum(

                    rule.key not in self._buckets

                    for rule in rules
                )

                if (
                    len(self._buckets) + new_keys
                    > self._max_keys
                ):

                    return RateLimitDecision(

                        allowed=False,

                        retry_after=60,

                        blocked_rule="capacity"
                    )


            # ======================================
            # Consume All Limits Atomically
            # ======================================

            for rule in rules:

                bucket = self._buckets.setdefault(

                    rule.key,

                    {
                        "timestamps": deque(),

                        "window_seconds":
                            rule.window_seconds
                    }
                )

                bucket["timestamps"].append(
                    now
                )

            return RateLimitDecision(
                allowed=True
            )


    # ==============================================
    # Reset
    # ==============================================

    def reset(self):

        with self._lock:

            self._buckets.clear()

            self._last_cleanup = self._clock()


    # ==============================================
    # Runtime Statistics
    # ==============================================

    def get_statistics(self):

        with self._lock:

            self._cleanup(
                self._clock()
            )

            return {

                "active_keys":
                    len(self._buckets),

                "tracked_requests":
                    sum(

                        len(bucket["timestamps"])

                        for bucket
                        in self._buckets.values()
                    ),

                "max_keys":
                    self._max_keys
            }
