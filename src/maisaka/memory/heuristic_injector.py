"""Maisaka 启发式长期记忆与跨窗口自身历史发言自然拉起服务。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from time import time
from typing import Optional, Sequence
import asyncio
import re

from src.chat.message_receive.chat_manager import BotChatSession, chat_manager
from src.chat.message_receive.message import SessionMessage
from src.chat.utils.utils import is_bot_self
from src.common.message_repository import find_messages
from src.common.utils.math_utils import format_prompt_short_datetime
from src.config.config import global_config
from src.maisaka.memory.chat_memory import chat_memory_service

HEURISTIC_MEMORY_REFERENCE_MARKER = "【启发式记忆-内部参考】"
_SELF_HISTORY_LOOKBACK_SECONDS = 7 * 86400
_SELF_HISTORY_FETCH_LIMIT = 600
_SELF_HISTORY_MAX_RELEVANT = 3
_SELF_HISTORY_MIN_SCORE = 9.0

_BRACKET_MEDIA_RE = re.compile(r"\[(?:图片|表情包?|动画表情|回复了|引用|视频|语音|文件)[^\]]*(?:\]|$)")
_SIMPLE_BRACKET_RE = re.compile(r"\[[^\[\]]*\]")
_MENTION_RE = re.compile(r"@\S+")
_HISTORICAL_NOISE_RE = re.compile(
    r"不对[，,]直接说|属于是|了这是|是吧[？?]?$|了吧[？?]?$|是不是直接|这是直接.{1,12}了$|真是.{1,8}了$|罢了$|打个样|交版权费|[A-Za-z]{4,}\s+[A-Za-z]{4,}"
)
_NON_WORD_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOP_CHARS = frozenset("的了是在有和就都而及与着或一个我你他她它们这那哪吗呢吧啊呀哦哈啦呗嘛噢喔捏艹草什么啥怎么给让去来点")
_TOPIC_CHARS = frozenset("吃喝玩买抽睡看听穿住行肝氪歪饭菜面粉肉鸡猪牛羊鱼虾茶酒咖啡奶歌剧番游号卡钱班")
_TOPIC_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "吃", "喝", "饭", "菜", "面", "粉", "肉", "鸡", "猪", "牛", "羊", "鱼", "虾",
            "饺", "锅", "汤", "粥", "饼", "茶", "酒", "奶", "饿", "饱", "点餐", "食谱",
            "外卖", "食堂", "夜宵", "宵夜", "早饭", "午饭", "晚饭", "螺蛳", "黄焖", "猪脚",
            "麻辣", "沙县", "烤肉", "炸鸡", "肯德基", "麦当劳", "火锅", "烧烤",
        }
    ),
    frozenset(
        {
            "玩", "游", "号", "局", "服", "段位", "匹配", "排位", "坐牢", "三角洲",
            "大红", "护航", "主播", "外挂", "手游", "端游", "开黑", "队友",
        }
    ),
    frozenset({"抽", "歪", "保底", "命", "潜", "专武", "出货", "沉船", "十连", "卡池", "金"}),
    frozenset({"买", "卖", "价", "钱", "降价", "分期", "背刺", "退差价", "耳机", "手机", "显卡"}),
    frozenset({"睡", "困", "早八", "上班", "下班", "加班", "熬夜", "课", "作业"}),
)


def _match_cluster_tokens(text: str, cluster: frozenset[str]) -> set[str]:
    norm = _normalize_colloquial(text)
    return {tok for tok in cluster if tok in norm}


def _clean_history_text(raw_text: str) -> str:
    text = _BRACKET_MEDIA_RE.sub("", str(raw_text or ""))
    prev = None
    while prev != text:
        prev = text
        text = _SIMPLE_BRACKET_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_colloquial(text: str) -> str:
    return (
        str(text or "")
        .lower()
        .replace("啥", "什么")
        .replace("咋", "怎么")
        .replace("哪儿", "哪里")
    )


def _extract_text_features(text: str) -> tuple[set[str], set[str], set[str]]:
    clean = _NON_WORD_RE.sub("", _normalize_colloquial(text))
    chars = {ch for ch in clean if ch not in _STOP_CHARS and "\u4e00" <= ch <= "\u9fff"}
    topic_chars = {ch for ch in clean if ch in _TOPIC_CHARS}
    bigrams = {
        clean[idx : idx + 2]
        for idx in range(len(clean) - 1)
        if not (clean[idx] in _STOP_CHARS and clean[idx + 1] in _STOP_CHARS)
    }
    words = set(_ASCII_TOKEN_RE.findall(clean))
    return chars, topic_chars, bigrams | words


@dataclass(frozen=True)
class HeuristicMemoryContext:
    """一次启发式记忆与历史发言注入的上下文。"""

    session: BotChatSession
    recent_messages: list[SessionMessage]
    focus_query: str = ""
    window_start_time: float = 0.0


@dataclass
class _SelfReplyExchange:
    time_label: str
    timestamp: float
    prompt_uid: str
    prompt_nick: str
    prompt_text: str
    prompt_directed: bool
    bot_text: str
    followup_text: str = ""


def _format_exchange_line(index: int, ex: _SelfReplyExchange) -> str:
    prefix = f"{index}. [{ex.time_label}] "
    prompt_part = f"{ex.prompt_nick}：“{ex.prompt_text}” → " if ex.prompt_text else ""
    followup_part = f"（{ex.followup_text}）" if ex.followup_text else ""
    return f"{prefix}{prompt_part}你曾回：“{ex.bot_text}”{followup_part}"


class HeuristicMemoryInjector:
    """根据聊天记忆与跨窗口自身历史发言构造内部参考。"""

    async def build_injection_message(
        self,
        *,
        session_id: str,
        anchor_message: Optional[SessionMessage] = None,
        source_messages: Optional[Sequence[SessionMessage]] = None,
    ) -> str:
        if not global_config.chat_memory.enabled:
            return ""
        session = chat_manager.get_existing_session_by_session_id(session_id)
        if session is None:
            return ""

        window_size = max(1, global_config.chat_memory.window_max_messages)
        recent_messages = await asyncio.to_thread(
            find_messages,
            session_id=session.session_id,
            limit=window_size,
            limit_mode="latest",
            filter_command=True,
        )
        if not recent_messages:
            return ""

        focus_messages = self._collect_focus_messages(anchor_message, source_messages, recent_messages)
        context = HeuristicMemoryContext(
            session=session,
            recent_messages=recent_messages,
            focus_query=self._build_focus_query(focus_messages),
            window_start_time=self._resolve_window_start_time(recent_messages),
        )
        long_term_section = await chat_memory_service.build_recall_injection(
            session_id=session.session_id,
            anchor_message=anchor_message,
            source_messages=source_messages,
            recent_messages=recent_messages,
        )
        self_history_section = await self._build_self_reply_history_section(context)
        sections = [section for section in (long_term_section, self_history_section) if section.strip()]
        return f"{HEURISTIC_MEMORY_REFERENCE_MARKER}\n" + "\n\n".join(sections) if sections else ""

    @staticmethod
    def _collect_focus_messages(
        anchor_message: Optional[SessionMessage],
        source_messages: Optional[Sequence[SessionMessage]],
        recent_messages: Sequence[SessionMessage],
    ) -> list[SessionMessage]:
        items: list[SessionMessage] = []
        seen_ids: set[str] = set()
        for message in [*(source_messages or []), anchor_message]:
            if message is None:
                continue
            message_id = str(getattr(message, "message_id", "") or "")
            if message_id and message_id in seen_ids:
                continue
            if message_id:
                seen_ids.add(message_id)
            items.append(message)
        if items:
            return items[-3:]
        human_recent = [
            message
            for message in recent_messages
            if not is_bot_self(str(getattr(message, "platform", "") or ""), str(message.message_info.user_info.user_id or ""))
        ]
        return human_recent[-2:]

    @staticmethod
    def _build_focus_query(focus_messages: Sequence[SessionMessage]) -> str:
        parts: list[str] = []
        for message in focus_messages[-3:]:
            cleaned = _clean_history_text(getattr(message, "processed_plain_text", ""))
            if cleaned and cleaned not in parts:
                parts.append(cleaned)
        return " ".join(parts).strip()

    @classmethod
    def _resolve_window_start_time(cls, recent_messages: Sequence[SessionMessage]) -> float:
        timestamps = [cls._extract_timestamp(message) for message in recent_messages]
        return min((timestamp for timestamp in timestamps if timestamp > 0), default=0.0)

    @staticmethod
    def _extract_timestamp(message: SessionMessage) -> float:
        raw_time = getattr(message, "time", None) or getattr(message, "timestamp", None)
        if isinstance(raw_time, (int, float)):
            return float(raw_time)
        if isinstance(raw_time, datetime):
            return raw_time.timestamp()
        return 0.0

    async def _build_self_reply_history_section(self, context: HeuristicMemoryContext) -> str:
        now = time()
        history_messages = await asyncio.to_thread(
            find_messages,
            session_id=context.session.session_id,
            start_time=max(0.0, now - _SELF_HISTORY_LOOKBACK_SECONDS),
            before_time=context.window_start_time if context.window_start_time > 0 else None,
            limit=_SELF_HISTORY_FETCH_LIMIT,
            limit_mode="latest",
            filter_command=True,
        )
        if not history_messages:
            return ""

        exchanges = self._extract_self_reply_exchanges(history_messages)
        if not exchanges:
            return ""

        selected = self._select_self_reply_exchanges(
            exchanges=exchanges,
            focus_query=context.focus_query,
            now=now,
        )
        if not selected:
            return ""

        lines = [_format_exchange_line(idx, item) for idx, item in enumerate(selected, start=1)]
        return (
            "【你近期在本群的历史发言回顾-内部参考（跨天/前序窗口已说过的话，"
            "仅用于避免重复推荐和车轱辘话：遇到同类提问或接梗时必须换新内容与新句式，切勿模仿历史发言的句尾口癖）】\n"
            + "\n".join(lines)
        )

    def _extract_self_reply_exchanges(
        self,
        messages: Sequence[SessionMessage],
    ) -> list[_SelfReplyExchange]:
        by_id = {str(msg.message_id): msg for msg in messages if getattr(msg, "message_id", None)}
        exchanges: list[_SelfReplyExchange] = []
        consumed_indices: set[int] = set()
        idx = 0
        total = len(messages)

        while idx < total:
            if idx in consumed_indices:
                idx += 1
                continue
            msg = messages[idx]
            if not is_bot_self(str(getattr(msg, "platform", "") or ""), str(getattr(msg.message_info.user_info, "user_id", "") or "")):
                idx += 1
                continue

            bot_parts, bot_mids, first_rto, last_ts, next_idx = self._collect_bot_turn(
                messages, idx, consumed_indices
            )
            if not bot_parts:
                idx = next_idx
                continue

            ts = self._extract_timestamp(msg)
            p_uid, p_nick, p_text, p_directed = self._find_prompt_for_bot_turn(
                messages, idx, ts, first_rto, by_id
            )
            followup_text = self._find_followup_for_bot_turn(
                messages, next_idx, last_ts, bot_parts, bot_mids, consumed_indices
            )
            time_label = format_prompt_short_datetime(ts)
            exchanges.append(
                _SelfReplyExchange(
                    time_label=time_label,
                    timestamp=ts,
                    prompt_uid=p_uid,
                    prompt_nick=p_nick,
                    prompt_text=p_text,
                    prompt_directed=p_directed,
                    bot_text=" / ".join(bot_parts),
                    followup_text=followup_text,
                )
            )
            idx = next_idx

        return exchanges

    def _collect_bot_turn(
        self,
        messages: Sequence[SessionMessage],
        start_idx: int,
        consumed_indices: set[int],
    ) -> tuple[list[str], set[str], str, float, int]:
        first_msg = messages[start_idx]
        first_ts = self._extract_timestamp(first_msg)
        first_rto = str(getattr(first_msg, "reply_to", "") or "").strip()
        bot_parts: list[str] = []
        bot_mids: set[str] = set()
        last_ts = first_ts
        cur = start_idx

        while cur < len(messages):
            if cur in consumed_indices:
                cur += 1
                continue
            cand = messages[cur]
            if not is_bot_self(str(getattr(cand, "platform", "") or ""), str(getattr(cand.message_info.user_info, "user_id", "") or "")):
                break
            cand_ts = self._extract_timestamp(cand)
            cand_rto = str(getattr(cand, "reply_to", "") or "").strip()
            if cur > start_idx and (
                (cand_ts - last_ts) > 25.0
                or (cand_rto and first_rto and cand_rto != first_rto)
            ):
                break
            if getattr(cand, "message_id", None):
                bot_mids.add(str(cand.message_id))
            if not getattr(cand, "is_emoji", False) and not getattr(cand, "is_picture", False):
                cleaned = _clean_history_text(getattr(cand, "processed_plain_text", ""))
                if cleaned and len(cleaned) <= 80 and not _HISTORICAL_NOISE_RE.search(cleaned):
                    if cleaned not in bot_parts:
                        bot_parts.append(cleaned)
            if not first_rto and cand_rto:
                first_rto = cand_rto
            last_ts = cand_ts
            cur += 1

        return bot_parts, bot_mids, first_rto, last_ts, cur

    def _find_prompt_for_bot_turn(
        self,
        messages: Sequence[SessionMessage],
        bot_idx: int,
        bot_ts: float,
        reply_to_id: str,
        by_id: dict[str, SessionMessage],
    ) -> tuple[str, str, str, bool]:
        target_msg = by_id.get(reply_to_id) if reply_to_id else None
        if target_msg is None:
            for back_idx in range(bot_idx - 1, max(-1, bot_idx - 6), -1):
                cand = messages[back_idx]
                if is_bot_self(str(getattr(cand, "platform", "") or ""), str(getattr(cand.message_info.user_info, "user_id", "") or "")):
                    continue
                if (bot_ts - self._extract_timestamp(cand)) > 180.0:
                    break
                if _clean_history_text(getattr(cand, "processed_plain_text", "")):
                    target_msg = cand
                    break
        if target_msg is None:
            return "", "", "", False

        cleaned = _clean_history_text(getattr(target_msg, "processed_plain_text", ""))[:36]
        if not cleaned:
            return "", "", "", False
        uinfo = target_msg.message_info.user_info
        uid = str(getattr(uinfo, "user_id", "") or "")
        nick = str(getattr(uinfo, "user_nickname", "") or uid or "群友").strip()
        raw_text = str(getattr(target_msg, "processed_plain_text", "") or "")
        directed = bool(
            getattr(target_msg, "is_at", False)
            or getattr(target_msg, "is_mentioned", False)
            or "🍗" in raw_text
            or "麦" in raw_text
        )
        return uid, nick, cleaned, directed

    def _find_followup_for_bot_turn(
        self,
        messages: Sequence[SessionMessage],
        after_idx: int,
        last_bot_ts: float,
        bot_parts: Sequence[str],
        bot_mids: set[str],
        consumed_indices: set[int],
    ) -> str:
        followup_nick = ""
        followup_parts: list[str] = []
        followup_mids: set[str] = set()
        followup_uid = ""

        for fwd_idx in range(after_idx, min(len(messages), after_idx + 18)):
            cand = messages[fwd_idx]
            cand_ts = self._extract_timestamp(cand)
            if (cand_ts - last_bot_ts) > 180.0:
                break
            cand_uid = str(getattr(cand.message_info.user_info, "user_id", "") or "")
            if is_bot_self(str(getattr(cand, "platform", "") or ""), cand_uid):
                cand_rto_bot = str(getattr(cand, "reply_to", "") or "").strip()
                if followup_parts and (not cand_rto_bot or cand_rto_bot in followup_mids) and (cand_ts - last_bot_ts) <= 90.0:
                    next_parts, _, _, _, next_end = self._collect_bot_turn(messages, fwd_idx, consumed_indices)
                    for c_i in range(fwd_idx, next_end):
                        consumed_indices.add(c_i)
                    if next_parts:
                        joined_fb = " / ".join(followup_parts)
                        joined_next = " / ".join(next_parts)
                        return f"群友反馈：{followup_nick}：“{joined_fb}” → 你又回：“{joined_next}”"
                continue

            raw_ft = str(getattr(cand, "processed_plain_text", "") or "")
            cleaned_ft = _clean_history_text(raw_ft)[:28]
            if not cleaned_ft:
                continue
            cand_rto = str(getattr(cand, "reply_to", "") or "").strip()
            quoted_bot = cand_rto in bot_mids or any(bp[:5] and bp[:5] in raw_ft for bp in bot_parts)
            same_user_followup = bool(
                followup_uid
                and cand_uid == followup_uid
                and not cand_rto
                and "@" not in raw_ft
                and len(followup_parts) < 2
            )
            if quoted_bot or same_user_followup:
                if not followup_nick:
                    followup_nick = str(getattr(cand.message_info.user_info, "user_nickname", "") or cand_uid or "群友").strip()
                    followup_uid = cand_uid
                if cleaned_ft not in followup_parts:
                    followup_parts.append(cleaned_ft)
                if getattr(cand, "message_id", None):
                    followup_mids.add(str(cand.message_id))

        if not followup_parts:
            return ""
        return f"群友反馈：{followup_nick}：“{' / '.join(followup_parts)}”"

    @staticmethod
    def _select_self_reply_exchanges(
        *,
        exchanges: Sequence[_SelfReplyExchange],
        focus_query: str,
        now: float,
    ) -> list[_SelfReplyExchange]:
        selected: list[_SelfReplyExchange] = []
        seen_bot_texts: set[str] = set()

        if focus_query.strip():
            f_chars, f_topic, f_bg = _extract_text_features(focus_query)
            active_clusters = [c for c in _TOPIC_CLUSTERS if _match_cluster_tokens(focus_query, c)]
            scored: list[tuple[float, float, _SelfReplyExchange]] = []
            for ex in exchanges:
                cand_text = f"{ex.prompt_text} {ex.bot_text} {ex.followup_text}"
                c_chars, c_topic, c_bg = _extract_text_features(cand_text)
                score = (
                    len(f_bg & c_bg) * 3.0
                    + len(f_topic & c_topic) * 3.5
                    + len(f_chars & c_chars) * 1.0
                )
                for cluster in active_clusters:
                    bot_cluster_hits = _match_cluster_tokens(f"{ex.bot_text} {ex.followup_text}", cluster)
                    if bot_cluster_hits:
                        score += min(10.0, len(bot_cluster_hits) * 2.5)
                if score > 0 and ex.prompt_directed:
                    score += 1.5
                if score > 0 and ex.followup_text:
                    score += 2.5
                if score >= _SELF_HISTORY_MIN_SCORE:
                    scored.append((score, ex.timestamp, ex))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, ex in scored:
                norm_bot = ex.bot_text.strip()
                if norm_bot in seen_bot_texts:
                    continue
                seen_bot_texts.add(norm_bot)
                selected.append(ex)
                if len(selected) >= _SELF_HISTORY_MAX_RELEVANT:
                    break

        # 仅召回与当前焦点强相关的跨窗口历史，不再无条件兜底塞入近期无关发言，避免 Few-Shot 风格/口癖自传染。
        return selected


heuristic_memory_injector = HeuristicMemoryInjector()
