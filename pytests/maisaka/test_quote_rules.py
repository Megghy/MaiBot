"""Tests for src.maisaka.quote.rules and counter target_seconds."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from src.maisaka.quote.counter import ReplyQuoteContext, ReplyQuoteCounter
from src.maisaka.quote.rules import decide_quote, quote_probability


def test_group_quote_forced_when_target_far_or_stale() -> None:
    for freq in ("occasionally", "often"):
        for dist in (6, 8, 12):
            prob = quote_probability(
                text_length=12,
                previous_sender_self=False,
                previous_seconds=5.0,
                frequency=freq,
                target_distance=dist,
                target_seconds=20.0,
            )
            assert prob == 1.0
            should_quote, returned_prob = decide_quote(
                context=ReplyQuoteContext(
                    target_distance=dist,
                    previous_sender_id="other",
                    previous_seconds=5.0,
                    previous_burst=1,
                    target_seconds=20.0,
                ),
                bot_user_id="bot",
                text="测试回复",
                frequency=freq,
                is_group=True,
            )
            assert should_quote is True
            assert returned_prob == 1.0

        stale_prob = quote_probability(
            text_length=12,
            previous_sender_self=False,
            previous_seconds=900.0,
            frequency=freq,
            target_distance=0,
            target_seconds=900.0,
        )
        assert stale_prob == 1.0


def test_group_quote_never_overrides_target_distance_and_time() -> None:
    prob = quote_probability(
        text_length=12,
        previous_sender_self=False,
        previous_seconds=1000.0,
        frequency="never",
        target_distance=8,
        target_seconds=1200.0,
    )
    assert prob == 0.0
    should_quote, returned_prob = decide_quote(
        context=ReplyQuoteContext(
            target_distance=8,
            previous_sender_id="other",
            previous_seconds=1000.0,
            previous_burst=1,
            target_seconds=1200.0,
        ),
        bot_user_id="bot",
        text="测试回复",
        frequency="never",
        is_group=True,
    )
    assert should_quote is False
    assert returned_prob == 0.0


def test_group_quote_adjacent_and_mid_distance_curve() -> None:
    # 紧贴上一条且未冷场时，两档都不引用
    assert quote_probability(
        text_length=8,
        previous_sender_self=False,
        previous_seconds=60.0,
        frequency="occasionally",
        target_distance=0,
        target_seconds=180.0,
    ) == 0.0
    assert quote_probability(
        text_length=8,
        previous_sender_self=False,
        previous_seconds=60.0,
        frequency="often",
        target_distance=0,
        target_seconds=180.0,
    ) == 0.0

    # occasionally 档位随距离阶梯递增
    occ_probs = [
        quote_probability(
            text_length=8,
            previous_sender_self=False,
            previous_seconds=10.0,
            frequency="occasionally",
            target_distance=d,
            target_seconds=30.0,
        )
        for d in range(7)
    ]
    assert occ_probs == [0.0, 0.0, 0.10, 0.25, 0.45, 0.70, 1.0]

    # 冷场 5~15 分钟即使紧贴上一条也会平滑抬高引用概率
    p_5m = quote_probability(
        text_length=8,
        previous_sender_self=False,
        previous_seconds=300.0,
        frequency="occasionally",
        target_distance=0,
        target_seconds=300.0,
    )
    p_10m = quote_probability(
        text_length=8,
        previous_sender_self=False,
        previous_seconds=600.0,
        frequency="occasionally",
        target_distance=0,
        target_seconds=600.0,
    )
    assert p_5m == 0.3
    assert p_5m < p_10m < 1.0


def test_counter_snapshot_populates_target_seconds() -> None:
    t0 = datetime(2026, 12, 24, 10, 0, 0)
    counter = ReplyQuoteCounter("s-1")
    m1 = SimpleNamespace(
        session_id="s-1",
        is_notify=False,
        message_id="m-1",
        _quote_counter_position=None,
        received_at=t0,
        timestamp=t0,
        message_info=SimpleNamespace(user_info=SimpleNamespace(user_id="u-1")),
    )
    m2 = SimpleNamespace(
        session_id="s-1",
        is_notify=False,
        message_id="m-2",
        _quote_counter_position=None,
        received_at=t0 + timedelta(seconds=30),
        timestamp=t0 + timedelta(seconds=30),
        message_info=SimpleNamespace(user_info=SimpleNamespace(user_id="u-2")),
    )
    counter.record(m1)
    counter.record(m2)
    ctx = counter.snapshot(m1, now=t0 + timedelta(minutes=6))
    assert ctx is not None
    assert ctx.target_distance == 1
    assert ctx.target_seconds == 360.0


def test_private_quote_unchanged_for_distance_two() -> None:
    _, returned_prob = decide_quote(
        context=ReplyQuoteContext(
            target_distance=2,
            previous_sender_id="other",
            previous_seconds=5.0,
            previous_burst=1,
        ),
        bot_user_id="bot",
        text="测试回复",
        frequency="occasionally",
        is_group=False,
    )
    assert 0.0 < returned_prob < 1.0


def test_negative_distance_or_seconds_raises() -> None:
    with pytest.raises(ValueError):
        quote_probability(
            text_length=10,
            previous_sender_self=False,
            previous_seconds=5.0,
            frequency="often",
            target_distance=-1,
        )
    with pytest.raises(ValueError):
        quote_probability(
            text_length=10,
            previous_sender_self=False,
            previous_seconds=5.0,
            frequency="often",
            target_distance=0,
            target_seconds=-1.0,
        )
