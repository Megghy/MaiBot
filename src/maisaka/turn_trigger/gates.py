"""Maisaka 极简兜底消息触发门控（插件离线或未覆盖时生效）。"""

from dataclasses import dataclass
from typing import List, Literal, Sequence, Set, TYPE_CHECKING

from src.chat.message_receive.message import SessionMessage
from src.common.logger import get_logger
from src.services.bot_account_service import get_online_bot_accounts

if TYPE_CHECKING:
    from src.maisaka.runtime import MaisakaHeartFlowChatting


TurnGateDecision = Literal["trigger", "wait", "delay"]
logger = get_logger("maisaka_turn_scheduler")


@dataclass(frozen=True)
class TurnGateResult:
    """单个触发门控的判定结果。"""

    decision: TurnGateDecision
    detail: str
    delay_seconds: float = 0.0

    @property
    def should_trigger(self) -> bool:
        return self.decision == "trigger"


def filter_external_messages(
    runtime: "MaisakaHeartFlowChatting",
    pending_messages: Sequence[SessionMessage],
) -> List[SessionMessage]:
    """过滤掉当前平台已登录机器人自身发送的消息。"""

    online_accounts = {
        platform: get_online_bot_accounts(platform) for platform in {m.platform for m in pending_messages}
    }
    external_messages: List[SessionMessage] = []
    filtered_accounts: Set[str] = set()
    for message in pending_messages:
        user_id = str(message.message_info.user_info.user_id).strip()
        if user_id in online_accounts[message.platform]:
            filtered_accounts.add(f"platform={message.platform} 过滤bot_id = {user_id}（自身消息）")
        else:
            external_messages.append(message)
    for detail in sorted(filtered_accounts):
        logger.info(f"{runtime.log_prefix} {detail}")
    return external_messages


def evaluate_fallback_turn_gate(
    runtime: "MaisakaHeartFlowChatting",
    pending_messages: Sequence[SessionMessage],
) -> TurnGateResult:
    """插件未覆盖时的极简兜底：私聊直发，群聊仅依赖强制触发（@/提及）。"""

    external_messages = filter_external_messages(runtime, pending_messages)
    if not external_messages:
        return TurnGateResult(decision="wait", detail="没有新的外部消息 判定=等待更多消息")
    if not runtime.chat_stream.is_group_session:
        return TurnGateResult(decision="trigger", detail="私聊直发 判定=进入Planner")
    return TurnGateResult(decision="wait", detail="群聊兜底仅响应@/提及 判定=等待更多消息")
