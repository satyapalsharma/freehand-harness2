from rate_limiter import TokenBucket


def run_tests() -> None:
    tb = TokenBucket(capacity=5.0, refill_per_sec=2.0)
    # After 10 idle seconds, tokens must cap at capacity (5.0), not overflow to 25.0
    assert tb.allow(now=0.0, cost=3.0) is True
    assert tb.allow(now=10.0, cost=5.0) is True
    assert tb.allow(now=10.0, cost=1.0) is False, "Bucket overflowed capacity!"

    # Refill 1s at 2.0/sec -> 2.0 tokens available, timestamp must advance properly
    assert tb.allow(now=11.0, cost=2.0) is True
    assert tb.allow(now=11.2, cost=1.0) is False, "last_ts was not updated!"

    # Out-of-order / slightly older timestamp must not subtract tokens
    assert tb.allow(now=11.0, cost=1.0) is False
    assert round(tb.tokens, 3) >= 0.0
    print("ALL_RATE_LIMITER_TESTS_PASSED")


if __name__ == "__main__":
    run_tests()
