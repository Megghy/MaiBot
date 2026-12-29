"""Maisaka 消息触发调度。"""

from typing import TYPE_CHECKING

from src.common.logger import get_logger
from src.config.config import global_config

from .gates import TurnGateResult, evaluate_fallback_turn_gate
from .plugin_decision import PluginTurnDecision, has_turn_decision_owner

if TYPE_CHECKING:
    from src.maisaka.runtime import MaisakaHeartFlowChatting

logger = get_logger("maisaka_turn_scheduler")


class MessageTurnScheduler:
    """决定外部消息何时进入 Maisaka 内部循环。

    每次检查依次经过：消息防抖 → 快速反应续接 wait → 静默消费 → @/提及强制触发 → 极简兜底门控。
    每一步只返回判定，由 ``schedule_message_turn`` 统一投递或延迟重查。
    """

    def __init__(self, runtime: "MaisakaHeartFlowChatting") -> None:
        self._runtime = runtime
        self._plugin_decision = PluginTurnDecision(self)

    def _defer_plugin_recheck(self, delay_seconds: float) -> None:
        self._runtime._defer_message_turn_check(delay_seconds)

    def record_reply(self) -> None:
        """兼容接口：保留供回复链路调用。"""

    def schedule_message_turn(self) -> None:
        runtime = self._runtime
        if runtime._agent_state == runtime._STATE_WAIT:
            if runtime._is_reply_frequency_silent():
                runtime._enter_stop_state()
            elif not global_config.chat.reply_timing.planner_message_steering:
                if runtime.chat_stream.is_group_session:
                    return
                logger.info(f"{runtime.log_prefix} 私聊 wait 期间收到新消息，结束等待并进入 Planner")
                runtime._enter_running_state()

        if runtime._message_turn_scheduled:
            return

        pending_count = runtime._get_pending_message_count()
        if pending_count <= 0:
            if has_turn_decision_owner(runtime) and self._plugin_decision.is_recheck_ready():
                runtime._enqueue_message_turn("decision")
            return

        if has_turn_decision_owner(runtime) and runtime._get_message_quiet_period_remaining_seconds() <= 0:
            if not self._plugin_decision.is_waiting_for_new_message():
                runtime._enqueue_message_turn("decision")
            return

        result = self._evaluate(pending_count)
        if result.decision == "delay":
            logger.debug(f"{runtime.log_prefix} 回复调度 待处理={pending_count} {result.detail}")
            runtime._defer_message_turn_check(result.delay_seconds)
            return

        logger.info(f"{runtime.log_prefix} 回复调度 待处理={pending_count} {result.detail}")
        if result.should_trigger:
            if runtime._agent_state == runtime._STATE_WAIT:
                runtime._cancel_wait_timeout_task()
                # 保留挂起状态到消费触发时，避免原工具批次收尾清掉 wait 调用关联。
                runtime._update_stage_status("等待已打断", "收到新消息，准备继续思考")
            runtime._enqueue_message_turn()

    def _evaluate(self, pending_count: int) -> TurnGateResult:
        """按流水线顺序返回第一个给出结论的判定。"""
        del pending_count

        runtime = self._runtime
        quiet_seconds = runtime._get_message_quiet_period_remaining_seconds()
        if quiet_seconds > 0:
            return TurnGateResult(
                decision="delay",
                detail=f"等待消息防抖收齐本批 剩余={quiet_seconds:.3f}s",
                delay_seconds=quiet_seconds,
            )

        if runtime._agent_state == runtime._STATE_WAIT:
            return TurnGateResult(decision="trigger", detail="快速反应模式收到新消息，提前结束 wait 并进入 Planner")

        frequency = runtime._get_effective_reply_frequency()
        if runtime._is_reply_frequency_silent():
            return TurnGateResult(decision="trigger", detail=f"调度=静默消费 频率={frequency:.3f}")

        if runtime._has_forced_turn_trigger():
            return TurnGateResult(decision="trigger", detail=f"调度=强制触发 频率={frequency:.3f}")

        fallback_result = evaluate_fallback_turn_gate(
            runtime,
            runtime.message_cache[runtime._last_processed_index :],
        )
        return TurnGateResult(
            decision=fallback_result.decision,
            detail=f"频率={frequency:.3f} {fallback_result.detail}",
        )
