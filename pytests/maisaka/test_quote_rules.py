"""Tests for src.maisaka.quote.rules."""

import pytest

from src.maisaka.quote.counter import ReplyQuoteContext
from src.maisaka.quote.rules import decide_quote, quote_probability


def test_group_quote_forced_when_target_distance_at_least_two() -> None:
    for freq in ("occasionally", "often"):
        for dist in (2, 3, 6):
            prob = quote_probability(
                text_length=12,
                previous_sender_self=False,
                previous_seconds=5.0,
                frequency=freq,
                target_distance=dist,
            )
            assert prob == 1.0
            should_quote, returned_prob = decide_quote(
                context=ReplyQuoteContext(
                    target_distance=dist,
                    previous_sender_id="other",
                    previous_seconds=5.0,
                    previous_burst=1,
                ),
                bot_user_id="bot",
                text="测试回复",
                frequency=freq,
                is_group=True,
            )
            assert should_quote is True
            assert returned_prob == 1.0


def test_group_quote_never_overrides_target_distance() -> None:
    prob = quote_probability(
        text_length=12,
        previous_sender_self=False,
        previous_seconds=5.0,
        frequency="never",
        target_distance=5,
    )
    assert prob == 0.0
    should_quote, returned_prob = decide_quote(
        context=ReplyQuoteContext(
            target_distance=5,
            previous_sender_id="other",
            previous_seconds=5.0,
            previous_burst=1,
        ),
        bot_user_id="bot",
        text="测试回复",
        frequency="never",
        is_group=True,
    )
    assert should_quote is False
    assert returned_prob == 0.0


def test_group_quote_adjacent_targets_keep_probabilistic_behavior() -> None:
    p0 = quote_probability(
        text_length=12,
        previous_sender_self=False,
        previous_seconds=5.0,
        frequency="often",
        target_distance=0,
    )
    p1 = quote_probability(
        text_length=12,
        previous_sender_self=False,
        previous_seconds=5.0,
        frequency="often",
        target_distance=1,
    )
    assert 0.0 < p0 < p1 < 1.0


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


def test_negative_distance_raises() -> None:
    with pytest.raises(ValueError):
        quote_probability(
            text_length=10,
            previous_sender_self=False,
            previous_seconds=5.0,
            frequency="often",
            target_distance=-1,
        )
