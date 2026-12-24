"""群聊与私聊固定引用概率，使用统一计数器快照。"""

from typing import Literal, TYPE_CHECKING

import math
import random

if TYPE_CHECKING:
    from .counter import ReplyQuoteContext

QuoteFrequency = Literal["never", "occasionally", "often"]

# 群聊引用阶梯：紧贴上一条不引用，随间隔条数递增，间隔 >= 6 条或目标距今 >= 15 分钟时强制引用。
_GROUP_DISTANCE_PROBABILITY: dict[str, tuple[float, ...]] = {
    "occasionally": (0.0, 0.0, 0.10, 0.25, 0.45, 0.70),
    "often": (0.0, 0.10, 0.25, 0.45, 0.65, 0.85),
}
_GROUP_FORCE_DISTANCE = 6
_GROUP_TIME_START_SECONDS = 300.0
_GROUP_TIME_FORCE_SECONDS = 900.0


def quote_probability(
    *,
    text_length: int,
    previous_sender_self: bool,
    previous_seconds: float,
    frequency: QuoteFrequency,
    target_distance: int,
    target_seconds: float | None = None,
) -> float:
    """群聊按目标距离与目标距今时间差决定引用概率。"""
    if target_distance < 0:
        raise ValueError("引用目标距离不能为负数")
    if target_seconds is not None and target_seconds < 0:
        raise ValueError("引用目标时间差不能为负数")
    if frequency == "never":
        return 0.0
    if frequency not in ("occasionally", "often"):
        raise ValueError(f"未知的群聊引用频率：{frequency}")
    if target_distance >= _GROUP_FORCE_DISTANCE:
        return 1.0
    if target_seconds is not None and target_seconds >= _GROUP_TIME_FORCE_SECONDS:
        return 1.0

    dist_prob = _GROUP_DISTANCE_PROBABILITY[frequency][target_distance]
    time_prob = 0.0
    if target_seconds is not None and target_seconds >= _GROUP_TIME_START_SECONDS:
        progress = min(
            1.0,
            (target_seconds - _GROUP_TIME_START_SECONDS)
            / (_GROUP_TIME_FORCE_SECONDS - _GROUP_TIME_START_SECONDS),
        )
        base = 0.30 if frequency == "occasionally" else 0.50
        time_prob = base + (1.0 - base) * progress
    return min(1.0, max(dist_prob, time_prob))


def private_quote_probability(
    *, text_length: int, previous_sender_self: bool, previous_seconds: float,
    previous_burst: int, target_distance: int, frequency: QuoteFrequency,
) -> float:
    """私聊固定公式，距离参数为中间隔的消息数。

    群聊上下文共用零基距离；转成公式中的往前第几条后，最多按第32条计算，
    避免超出拟合窗口继续外推。系数来自离线AI弱标签试验，不在线更新。
    """
    if target_distance < 0:
        raise ValueError("引用目标距离不能为负数")
    if frequency == "never":
        return 0.0
    if frequency not in ("occasionally", "often"):
        raise ValueError(f"未知的私聊引用频率：{frequency}")
    z = -4.176576611204103
    if previous_sender_self:
        z += -2.0390866101745555 if previous_seconds <= 3 else 0.407259409803155
    else:
        z += 0.6811570734750046 * math.log2(max(1, min(previous_burst, 16)))
    if text_length == 0:
        z -= 3.4527659205203576
    z += 0.521800209819322 * math.log2(min(target_distance + 1, 32))
    probability = 1 / (1 + math.exp(-z))
    return min(1.0, probability * (2 if frequency == "often" else 1))


def decide_quote(
    *, context: "ReplyQuoteContext | None", bot_user_id: str, text: str, frequency: QuoteFrequency, is_group: bool,
) -> tuple[bool, float]:
    """窗口内按公式抽签，窗口外或历史目标无序号时引用；不引用档优先。"""
    if frequency == "never":
        return False, 0.0
    if frequency not in ("occasionally", "often"):
        raise ValueError(f"未知的引用频率：{frequency}")
    if context is None or context.target_distance is None:
        return True, 1.0
    common = dict(
        text_length=len(text.strip()), previous_sender_self=context.previous_sender_id == bot_user_id,
        previous_seconds=context.previous_seconds, target_distance=context.target_distance, frequency=frequency,
    )
    probability = (
        quote_probability(target_seconds=context.target_seconds, **common) if is_group
        else private_quote_probability(previous_burst=context.previous_burst, **common)
    )
    return random.random() < probability, probability
