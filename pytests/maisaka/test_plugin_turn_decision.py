import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from src.maisaka.turn_trigger import plugin_decision as decisions
from src.maisaka.turn_trigger import scheduler as scheduling
from src.maisaka.turn_trigger.gates import TurnGateResult
from src.maisaka.turn_trigger.scheduler import MessageTurnScheduler


@pytest.fixture
def turn(monkeypatch):
    message = SimpleNamespace(message_id="one")
    runtime = SimpleNamespace(
        session_id="group", message_cache=[message], _last_processed_index=0,
        _agent_state="stop", _STATE_WAIT="wait", _cycle_counter=1, log_prefix="[test]",
        _is_reply_frequency_silent=lambda: False, _is_planner_continuation_active=lambda: False,
        _mark_message_turn_unscheduled=Mock(), _schedule_message_turn=Mock(),
        _defer_message_turn_check=Mock(), _update_stage_status=Mock(),
        _consume_forced_turn_reason=Mock(), _collect_pending_messages=Mock(return_value=[message]),
        _reasoning_engine=SimpleNamespace(
            _ingest_messages=AsyncMock(), _emit_flow_step=AsyncMock(),
            _post_process_chat_history_after_cycle=AsyncMock(),
        ),
    )
    manager = SimpleNamespace(
        hook_dispatcher=SimpleNamespace(count_blocking_subscribers=Mock(return_value=1)),
        invoke_hook=AsyncMock(return_value=SimpleNamespace(
            errors=[], aborted=False, kwargs={"result": {"action": "wait"}},
        )),
    )
    monkeypatch.setattr(decisions, "get_plugin_runtime_manager", lambda: manager)
    monkeypatch.setattr(decisions, "build_turn_request", Mock(return_value={"version": 1}))
    monkeypatch.setattr(decisions, "emit_turn_decision", AsyncMock())
    scheduler = SimpleNamespace(_runtime=runtime, _evaluate=Mock())
    return runtime, manager, decisions.PluginTurnDecision(scheduler), scheduler


def test_single_owner_and_lifecycle_contract(turn):
    runtime, manager, _, _ = turn
    assert decisions.has_turn_decision_owner(runtime)
    runtime._agent_state = "wait"
    assert not decisions.has_turn_decision_owner(runtime)
    runtime._agent_state = "stop"
    runtime._is_planner_continuation_active = lambda: True
    assert not decisions.has_turn_decision_owner(runtime)
    runtime._is_planner_continuation_active = lambda: False
    runtime._is_reply_frequency_silent = lambda: True
    assert not decisions.has_turn_decision_owner(runtime)
    manager.hook_dispatcher.count_blocking_subscribers.return_value = 2
    with pytest.raises(RuntimeError, match="Only one"):
        decisions.has_turn_decision_owner(runtime)


@pytest.mark.asyncio
async def test_stale_snapshot_requeues_without_applying_plugin_state(turn):
    runtime, manager, policy, _ = turn

    async def decide(*args, **kwargs):
        runtime.message_cache.append(SimpleNamespace(message_id="new"))
        return SimpleNamespace(errors=[], aborted=False, kwargs={"result": {"action": "consume"}})

    manager.invoke_hook.side_effect = decide
    assert await policy.run()
    assert manager.invoke_hook.await_count == 1
    runtime._collect_pending_messages.assert_not_called()
    runtime._schedule_message_turn.assert_called_once()


@pytest.mark.asyncio
async def test_wait_retains_input_until_a_new_message(turn):
    runtime, manager, policy, _ = turn
    manager.invoke_hook.return_value.kwargs["result"] = {
        "action": "wait",
        "detail": "Jev wait p=0.960",
        "metadata": {
            "provider": "jev",
            "model": "jev-1.14.0",
            "tone": "normal",
            "conversation": "active",
            "elapsed_ms": 420.5,
            "probabilities": {"action": {"reply": 0.03, "wait": 0.96, "consume": 0.01}},
        },
    }
    assert await policy.run()
    assert policy.is_waiting_for_new_message()
    runtime._collect_pending_messages.assert_not_called()
    decisions.emit_turn_decision.assert_awaited_once()
    emitted = decisions.emit_turn_decision.await_args.kwargs
    assert emitted["action"] == "wait"
    assert emitted["model_name"] == "jev-1.14.0"
    assert emitted["tone"] == "normal"
    assert emitted["duration_ms"] == 420.5
    assert emitted["probabilities"]["action"]["wait"] == 0.96
    assert manager.invoke_hook.await_args.args == ("maisaka.turn.completed",)
    runtime.message_cache.append(SimpleNamespace(message_id="new"))
    assert not policy.is_waiting_for_new_message()


@pytest.mark.asyncio
async def test_planner_handoff_preserves_pending_messages(turn):
    runtime, manager, policy, _ = turn
    hints: list[str] = []
    reply_refs: list[str] = []
    runtime._set_pending_planner_decision_hint = hints.append
    runtime._set_pending_planner_reply_reference = reply_refs.append
    manager.invoke_hook.return_value.kwargs["result"] = {
        "action": "planner",
        "message_id": "one",
        "reply_reference": "对方带有挑衅意味，按火力对等反击。",
        "detail": "Jev planner p=0.920 tone=hostile emoji=none",
        "metadata": {"provider": "jev", "tone": "hostile", "emoji": "none", "conversation": "active"},
    }
    assert not await policy.run()
    runtime._collect_pending_messages.assert_not_called()
    assert manager.invoke_hook.await_count == 2
    assert len(hints) == 1
    assert "挑衅" not in hints[0]
    assert "tone=hostile" not in hints[0]
    assert "one" in hints[0]
    assert reply_refs == ["对方带有挑衅意味，按火力对等反击。"]


@pytest.mark.asyncio
async def test_recheck_planner_handoff_preserves_target_and_starts_planner_without_pending_messages(turn):
    from src.maisaka.reasoning_engine import MaisakaReasoningEngine

    runtime, manager, policy, _ = turn
    target_msg = runtime.message_cache[0]
    runtime._last_processed_index = len(runtime.message_cache)
    runtime._has_pending_messages = lambda: False
    runtime.find_source_message_by_id = Mock(return_value=target_msg)
    stored_target: list[object] = []
    runtime._set_pending_planner_target_message = stored_target.append
    runtime._consume_pending_planner_target_message = lambda: stored_target.pop(0) if stored_target else None
    runtime._set_pending_planner_decision_hint = Mock()
    runtime._set_pending_planner_reply_reference = Mock()
    runtime._enter_running_state = Mock()
    runtime._has_pending_wait_tool_call = lambda: False
    policy._recheck_ready = True

    manager.invoke_hook.return_value.kwargs["result"] = {
        "action": "planner",
        "message_id": "one",
        "reply_reference": "核查后简短回答",
        "detail": "Curator planner",
        "metadata": {"provider": "curator", "tone": "normal", "emoji": "none", "conversation": "idle"},
    }
    assert not await policy.run()
    assert stored_target == [target_msg]
    assert manager.invoke_hook.await_count == 2

    engine = MaisakaReasoningEngine.__new__(MaisakaReasoningEngine)
    engine._runtime = runtime
    engine._drain_ready_turn_triggers = lambda trigger: (trigger == "message", False, False)
    start_ctx = await engine._prepare_turn_start_context("message")
    assert start_ctx.cached_messages == []
    assert start_ctx.trigger_message is target_msg
    runtime._enter_running_state.assert_called_once()
    runtime._mark_message_turn_unscheduled.assert_called_once()
    assert stored_target == []


@pytest.mark.asyncio
async def test_recheck_planner_handoff_skips_when_target_missing(turn):
    runtime, manager, policy, _ = turn
    runtime._last_processed_index = len(runtime.message_cache)
    runtime._has_pending_messages = lambda: False
    runtime.find_source_message_by_id = Mock(return_value=None)
    policy._recheck_ready = True

    manager.invoke_hook.return_value.kwargs["result"] = {
        "action": "planner",
        "message_id": "gone",
        "reply_reference": "核查后简短回答",
        "detail": "Curator planner",
        "metadata": {"provider": "curator", "tone": "normal", "emoji": "none", "conversation": "idle"},
    }
    assert await policy.run()
    assert manager.invoke_hook.await_count == 1
    runtime._mark_message_turn_unscheduled.assert_called_once()


@pytest.mark.asyncio
async def test_recheck_planner_handoff_drops_stale_hint_when_new_message_arrives(turn):
    from src.maisaka.reasoning_engine import MaisakaReasoningEngine

    runtime, _, _, _ = turn
    stale_target = SimpleNamespace(message_id="old")
    new_message = SimpleNamespace(message_id="new")
    runtime._has_pending_messages = lambda: True
    runtime._wait_for_message_quiet_period = AsyncMock()
    runtime._collect_pending_messages = Mock(return_value=[new_message])
    runtime._enter_running_state = Mock()
    runtime._has_pending_wait_tool_call = lambda: False
    runtime._consume_pending_planner_target_message = Mock(return_value=stale_target)
    runtime._consume_pending_planner_decision_hint = Mock(return_value="stale hint")
    runtime._consume_pending_planner_reply_reference = Mock(return_value="stale ref")

    engine = MaisakaReasoningEngine.__new__(MaisakaReasoningEngine)
    engine._runtime = runtime
    engine._drain_ready_turn_triggers = lambda trigger: (trigger == "message", False, False)
    engine._ingest_messages = AsyncMock()

    start_ctx = await engine._prepare_turn_start_context("message")
    assert start_ctx.cached_messages == [new_message]
    assert start_ctx.trigger_message is new_message
    runtime._consume_pending_planner_decision_hint.assert_called_once()
    runtime._consume_pending_planner_reply_reference.assert_called_once()


@pytest.mark.asyncio
async def test_pass_restores_native_delay_without_another_model_request(turn):
    runtime, manager, policy, scheduler = turn
    manager.invoke_hook.return_value.kwargs["result"] = {"action": "pass"}
    scheduler._evaluate.return_value = TurnGateResult(decision="delay", delay_seconds=3, detail="backoff")
    assert await policy.run()
    runtime._defer_message_turn_check.assert_called_once_with(3)
    assert manager.invoke_hook.await_count == 1


@pytest.mark.asyncio
async def test_consume_uses_original_ingestion_and_compaction(turn):
    runtime, manager, _, _ = turn
    await decisions.apply_decision(runtime, decisions.TurnDecision(action="consume"), runtime.message_cache)
    runtime._reasoning_engine._ingest_messages.assert_awaited_once_with(runtime.message_cache)
    runtime._reasoning_engine._post_process_chat_history_after_cycle.assert_awaited_once()
    assert manager.invoke_hook.await_args.kwargs["sent"] is False
    runtime._schedule_message_turn.assert_called_once()


@pytest.mark.asyncio
async def test_invalid_reply_target_does_not_consume_messages(turn):
    runtime, _, _, _ = turn
    result = decisions.TurnDecision(action="reply", message_id="wrong", reply_reference="respond")
    with pytest.raises(ValueError, match="outside"):
        await decisions.apply_decision(runtime, result, runtime.message_cache)
    runtime._collect_pending_messages.assert_not_called()


@pytest.mark.asyncio
async def test_failed_reply_does_not_commit_decision_state(turn, monkeypatch):
    runtime, manager, _, _ = turn
    monkeypatch.setattr(decisions, "reply_from_decision", AsyncMock(side_effect=RuntimeError("failed")))
    result = decisions.TurnDecision(action="reply", message_id="one", reply_reference="respond")
    with pytest.raises(RuntimeError, match="failed"):
        await decisions.apply_decision(runtime, result, runtime.message_cache)
    manager.invoke_hook.assert_not_awaited()
    runtime._mark_message_turn_unscheduled.assert_called_once()
    runtime._schedule_message_turn.assert_called_once()


@pytest.mark.asyncio
async def test_model_or_completion_errors_propagate(turn):
    runtime, manager, policy, _ = turn
    manager.invoke_hook.return_value.errors = ["timeout"]
    with pytest.raises(RuntimeError, match="decision failed"):
        await policy.run()
    runtime._collect_pending_messages.assert_not_called()
    with pytest.raises(RuntimeError, match="completion notification failed"):
        await decisions.complete_decision(runtime, decisions.TurnDecision(), sent=False)


def test_hook_schema_validates_result_and_completion_contract():
    specs = decisions.build_turn_decision_hook_specs()
    assert specs[0].parameters_schema["properties"]["result"]["$ref"] == "#/$defs/TurnDecision"
    assert not specs[1].allow_kwargs_mutation
    assert specs[1].parameters_schema["required"] == ["session_id", "result", "sent", "timestamp"]
    empty_ref = decisions.TurnDecision(action="reply", message_id="one")
    assert empty_ref.reply_reference == ""
    with pytest.raises(ValidationError):
        decisions.TurnDecision(action="reply")


def test_debounce_precedes_plugin_and_wait_blocks_only_unchanged_batch(turn, monkeypatch):
    runtime, _, _, _ = turn
    monkeypatch.setattr(scheduling, "has_turn_decision_owner", lambda _: True)
    runtime._message_turn_scheduled = False
    runtime._get_pending_message_count = lambda: 1
    runtime._get_message_quiet_period_remaining_seconds = lambda: 1.5
    runtime._enqueue_message_turn = Mock()
    scheduler = MessageTurnScheduler(runtime)
    scheduler.schedule_message_turn()
    runtime._enqueue_message_turn.assert_not_called()
    runtime._defer_message_turn_check.assert_called_once_with(1.5)
    runtime._get_message_quiet_period_remaining_seconds = lambda: 0
    scheduler.schedule_message_turn()
    runtime._enqueue_message_turn.assert_called_once_with("decision")
    scheduler._plugin_decision._waiting_message = runtime.message_cache[-1]
    scheduler.schedule_message_turn()
    assert runtime._enqueue_message_turn.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("Jev unavailable"), asyncio.CancelledError()])
async def test_decision_failure_releases_queue_reservation_before_propagating(turn, failure):
    from src.maisaka.reasoning_engine import MaisakaReasoningEngine

    owner, _, _, _ = turn
    owner._running = True
    owner._internal_turn_queue = asyncio.Queue()
    owner._internal_turn_queue.put_nowait("decision")
    owner._message_turn_scheduler = SimpleNamespace(_plugin_decision=SimpleNamespace(run=AsyncMock(side_effect=failure)))
    owner._log_internal_loop_cancelled = Mock()
    engine = MaisakaReasoningEngine.__new__(MaisakaReasoningEngine)
    engine._runtime = owner
    with pytest.raises(type(failure)):
        await engine.run_loop()
    owner._mark_message_turn_unscheduled.assert_called_once()
    owner._collect_pending_messages.assert_not_called()


@pytest.mark.asyncio
async def test_private_session_bypasses_plugin_and_replies_directly(turn, monkeypatch):
    runtime, manager, policy, _ = turn
    runtime.chat_stream = SimpleNamespace(is_group_session=False)
    reply_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(decisions, "reply_from_decision", reply_mock)
    assert await policy.run()
    manager.invoke_hook.assert_not_awaited()
    reply_mock.assert_awaited_once()
    called_decision = reply_mock.await_args.args[1]
    assert called_decision.action == "reply"
    assert called_decision.message_id == "one"
    assert called_decision.reply_reference == decisions.PRIVATE_DIRECT_REPLY_REFERENCE
    assert called_decision.context_message_ids == []


@pytest.mark.asyncio
async def test_build_retro_reply_history_filters_by_allowed_message_ids_before_hydration(monkeypatch):
    from src.maisaka import runtime as runtime_module
    from src.maisaka.runtime import MaisakaHeartFlowChatting

    messages = [
        SimpleNamespace(message_id="m-1", is_notify=False),
        SimpleNamespace(message_id="m-2", is_notify=False),
        SimpleNamespace(message_id="m-3", is_notify=False),
    ]
    monkeypatch.setattr(runtime_module, "find_messages", Mock(return_value=messages))
    monkeypatch.setattr(runtime_module, "select_messages_after_latest_clear_marker", lambda items: items)

    hydrated_ids: list[str] = []

    async def fake_build_history_message(message, source_kind):
        hydrated_ids.append(message.message_id)
        return SimpleNamespace(message_id=message.message_id, source_kind=source_kind)

    chatting = MaisakaHeartFlowChatting.__new__(MaisakaHeartFlowChatting)
    chatting.session_id = "group"
    chatting.chat_stream = SimpleNamespace(is_group_session=True)
    chatting._resolve_restored_message_source_kind = lambda _: "user"
    chatting._reasoning_engine = SimpleNamespace(_build_history_message=fake_build_history_message)

    result = await chatting.build_retro_reply_history(allowed_message_ids={"m-1", "m-3"})
    assert [item.message_id for item in result] == ["m-1", "m-3"]
    assert hydrated_ids == ["m-1", "m-3"]


def test_encode_jev_image_asset_enforces_typesafe_dimension_bounds():
    import base64
    import io
    from PIL import Image

    for raw_size in [(400, 120), (100, 100), (2000, 1000), (640, 10357)]:
        img = Image.new("RGBA", raw_size, (255, 0, 0, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        asset = decisions._encode_jev_image_asset(buf.getvalue())
        assert asset is not None
        assert asset["format"] == "jpeg"
        decoded = Image.open(io.BytesIO(base64.b64decode(asset["data_base64"])))
        w, h = decoded.size
        assert 280 <= w <= 1568
        assert 280 <= h <= 1568

    assert decisions._format_jev_image_tag("img_1", "[图片，识别中.....]") == "[图片: img_1]"
    assert decisions._format_jev_image_tag("img_1", "[图片：金黄厚切炸猪排]") == "[图片: img_1 | 金黄厚切炸猪排]"
    assert decisions._format_jev_image_tag(None, "[图片：金黄厚切炸猪排]") == "[图片: 金黄厚切炸猪排]"


@pytest.mark.asyncio
async def test_reply_from_decision_dispatches_emoji_only_and_with_text():
    target = SimpleNamespace(message_id="m-1")

    async def fake_reply(reference, cycle, state, **kwargs):
        state.direct_reply_sent = True

    engine = SimpleNamespace(
        _start_cycle_round=AsyncMock(return_value=(SimpleNamespace(), "round-0")),
        _refresh_visual_placeholders_for_cycle=AsyncMock(),
        _post_process_chat_history_after_cycle=AsyncMock(),
        _build_planner_injected_user_messages=AsyncMock(return_value=[]),
        _reply_without_tool_call=AsyncMock(side_effect=fake_reply),
        _send_emoji_without_tool_call=AsyncMock(return_value=True),
        _finalize_cycle=AsyncMock(),
    )
    runtime = SimpleNamespace(
        _reasoning_engine=engine,
        _enter_running_state=Mock(),
        _enter_stop_state=Mock(),
        _update_stage_status=Mock(),
    )

    emoji_only_decision = decisions.TurnDecision(
        action="reply",
        message_id="m-1",
        reply_reference="respond",
        detail="Jev reply emoji=emoji_only",
        metadata={"emoji": "emoji_only"},
    )
    assert await decisions.reply_from_decision(runtime, emoji_only_decision, [target], target)
    engine._send_emoji_without_tool_call.assert_awaited_once()
    engine._reply_without_tool_call.assert_not_awaited()

    engine._send_emoji_without_tool_call.reset_mock()
    with_text_decision = decisions.TurnDecision(
        action="reply",
        message_id="m-1",
        reply_reference="respond",
        detail="Jev reply emoji=with_text",
        metadata={"emoji": "with_text"},
    )
    assert await decisions.reply_from_decision(runtime, with_text_decision, [target], target)
    engine._reply_without_tool_call.assert_awaited_once()
    engine._send_emoji_without_tool_call.assert_awaited_once()
    assert engine._send_emoji_without_tool_call.await_args.kwargs["append"] is True


def test_planner_turn_context_preserves_plugin_direction_and_tool_facts(monkeypatch):
    from src.chat.replyer.maisaka_generator_base import BaseMaisakaReplyGenerator
    from src.maisaka.builtin_tool import reply as reply_tool
    from src.maisaka.reasoning_engine import MaisakaReasoningEngine

    spec = reply_tool.get_tool_spec()
    assert spec.parameters_schema["required"] == ["msg_id"]
    assert "minLength" not in spec.parameters_schema["properties"]["reply_reference"]
    assert "reply_style" not in spec.parameters_schema["properties"]

    hint = decisions._build_planner_decision_hint(
        decisions.TurnDecision(
            action="planner",
            message_id="m-1",
            reply_reference="挑衅反击参考",
            detail="Jev planner p=0.900",
            metadata={"provider": "jev", "tone": "hostile", "emoji": "with_text"},
        )
    )
    assert "推荐语气与表情策略" not in hint
    assert "回复方向与网感参考" not in hint
    assert "挑衅反击参考" not in hint
    assert "禁止输出回复风格" in hint

    engine = MaisakaReasoningEngine.__new__(MaisakaReasoningEngine)
    engine._turn_plugin_reply_reference = "群友在吹显卡行情，按sarcastic轻吐槽风格接话"
    engine._turn_tool_fact_notes = []
    engine._record_turn_tool_fact("tool_search", "找到了 web_search")
    engine._record_turn_tool_fact("wait", "等待中")
    engine._record_turn_tool_fact("web_search", "RTX 5070 Ti 当前国内电商成交价约 6299-6899 元。")

    assert len(engine._turn_tool_fact_notes) == 1
    assert "[web_search]" in engine._turn_tool_fact_notes[0]

    merged = reply_tool._merge_planner_turn_context(
        {"msg_id": "m-1"},
        planner_reference="",
        plugin_reply_reference=engine._turn_plugin_reply_reference,
        tool_fact_notes=engine._turn_tool_fact_notes,
        extra_info_block="【熟人基线与近期脉络-内部参考】\n🌭 · 爱玩1958工业梗",
    )
    assert merged["reply_reference"] == "群友在吹显卡行情，按sarcastic轻吐槽风格接话"
    assert "[web_search]" in merged["_tool_facts_block"]
    assert "6299-6899" in merged["_tool_facts_block"]
    assert "1958工业梗" in merged["_extra_info_block"]

    explicit_preserved = reply_tool._merge_planner_turn_context(
        {"msg_id": "m-1", "_extra_info_block": "直连显式记忆"},
        planner_reference="",
        plugin_reply_reference="",
        tool_fact_notes=[],
        extra_info_block="不应覆盖",
    )
    assert explicit_preserved["_extra_info_block"] == "直连显式记忆"

    generator = object.__new__(BaseMaisakaReplyGenerator)
    monkeypatch.setattr(generator, "_select_temporary_reply_style", lambda: "")
    monkeypatch.setattr(generator, "_select_reply_style", lambda: "自然口语")
    monkeypatch.setattr(generator, "_build_reply_attachment_prompt", lambda **kwargs: "")
    retro_ctx = generator._build_retro_template_context(
        chat_history=[],
        reply_message=None,
        reply_reason="",
        reply_reference=merged["reply_reference"],
        reply_requirements="",
        extra_info_block=merged["_extra_info_block"],
        tool_facts_block=merged["_tool_facts_block"],
    )
    assert "以下是过往背景记忆" in retro_ctx["extra_info_block"]
    assert "1958工业梗" in retro_ctx["extra_info_block"]
    assert "6299-6899" in retro_ctx["extra_info_block"]
    assert retro_ctx["planner_reasoning"] == "群友在吹显卡行情，按sarcastic轻吐槽风格接话"


@pytest.mark.asyncio
async def test_multi_round_planner_keeps_first_round_memory_when_later_round_empty(monkeypatch):
    from src.maisaka.reasoning_engine import CycleRuntimeState, MaisakaReasoningEngine

    engine = MaisakaReasoningEngine.__new__(MaisakaReasoningEngine)
    engine._turn_extra_info_block = ""
    engine._runtime = SimpleNamespace(
        session_id="s-1",
        log_prefix="[test]",
        _chat_history=[],
        _cycle_counter=1,
        _consecutive_wait_count=0,
        _update_stage_status=Mock(),
    )
    engine._build_action_tool_definitions = AsyncMock(return_value=([], "deferred-tools"))
    engine._emit_flow_step = AsyncMock()
    engine._run_interruptible_planner = AsyncMock(return_value=None)
    monkeypatch.setattr("src.maisaka.reasoning_engine.resolve_enable_visual_planner", lambda: True)

    rounds = iter([
        ["deferred-tools", "【熟人基线】🌭爱玩梗"],
        ["deferred-tools"],
    ])
    engine._build_planner_injected_user_messages = AsyncMock(side_effect=lambda **kwargs: next(rounds))

    trigger = SimpleNamespace(message_id="m-1")
    await engine._run_planner_request(
        trigger_message=trigger,
        source_messages=[trigger],
        round_index=0,
        round_text="第 1 轮",
        state=CycleRuntimeState(),
    )
    assert engine._turn_extra_info_block == "【熟人基线】🌭爱玩梗"

    await engine._run_planner_request(
        trigger_message=trigger,
        source_messages=[trigger],
        round_index=1,
        round_text="第 2 轮",
        state=CycleRuntimeState(),
    )
    assert engine._turn_extra_info_block == "【熟人基线】🌭爱玩梗"


@pytest.mark.asyncio
async def test_planner_handoff_stores_raw_reply_reference(turn):
    runtime, manager, policy, _ = turn
    refs: list[str] = []
    runtime._set_pending_planner_reply_reference = refs.append
    manager.invoke_hook.return_value.kwargs["result"] = {
        "action": "planner",
        "message_id": "one",
        "reply_reference": "顺着吐槽风接话，查实后再回",
        "detail": "Curator planner",
        "metadata": {"provider": "curator", "tone": "sarcastic", "emoji": "none"},
    }
    assert not await policy.run()
    assert refs == ["顺着吐槽风接话，查实后再回"]


@pytest.mark.asyncio
async def test_reply_tool_stops_planner_after_success_or_abstain(monkeypatch):
    from src.maisaka.builtin_tool import reply as reply_tool
    from src.maisaka.builtin_tool.context import BuiltinToolRuntimeContext

    class FakeReplyer:
        def __init__(self, text: str) -> None:
            self._text = text

        async def generate_reply_with_context(self, **kwargs):
            return True, SimpleNamespace(
                completion=SimpleNamespace(response_text=self._text),
                metrics=SimpleNamespace(extra={}),
                monitor_detail={},
                error_message="",
            )

    target = SimpleNamespace(
        message_id="m-1",
        message_info=SimpleNamespace(
            user_info=SimpleNamespace(user_id="u-1", user_cardname="群友A", user_nickname="群友A")
        ),
    )
    runtime = SimpleNamespace(
        session_id="s-1",
        log_prefix="[test]",
        chat_stream=SimpleNamespace(platform="qq", is_group_session=True, group_id="g-1", user_id="bot"),
        _chat_history=[],
        find_source_message_by_id=lambda msg_id: target if msg_id == "m-1" else None,
        build_retro_reply_history=AsyncMock(return_value=[]),
        _build_replyer_chat_history=lambda **kwargs: [],
        _find_previous_reply_to_target=lambda msg_id: None,
        _update_stage_status=Mock(),
        record_planner_reply=Mock(),
        _reasoning_engine=SimpleNamespace(_refresh_chat_history_visual_placeholders=AsyncMock()),
    )
    tool_ctx = BuiltinToolRuntimeContext(engine=SimpleNamespace(), runtime=runtime)

    monkeypatch.setattr(reply_tool, "build_reply_monitor_detail", lambda result: {})
    monkeypatch.setattr(reply_tool, "_build_monitor_metadata", lambda result, reply_id: {"reply_id": reply_id})
    monkeypatch.setattr(reply_tool, "_resolve_reply_quote", AsyncMock(return_value=(False, 0.0)))
    monkeypatch.setattr(reply_tool, "_invoke_before_post_process_hook", AsyncMock(side_effect=lambda ctx, txt, *_: (txt, {"skip_post_process": True})))
    monkeypatch.setattr(reply_tool, "is_bot_self", lambda platform, uid: False)
    monkeypatch.setattr(
        reply_tool.send_service,
        "_send_to_target_with_message",
        AsyncMock(return_value=SimpleNamespace(message_id="sent-1")),
    )

    monkeypatch.setattr(reply_tool.replyer_manager, "get_replyer", lambda **kwargs: FakeReplyer("[PASS]"))
    abstain_res = await reply_tool.execute_reply(tool_ctx, {"msg_id": "m-1"}, call_id="c-1")
    assert abstain_res.success is True
    assert abstain_res.stop_after_execution is True

    monkeypatch.setattr(reply_tool.replyer_manager, "get_replyer", lambda **kwargs: FakeReplyer("拿衣架抽一顿"))
    sent_res = await reply_tool.execute_reply(tool_ctx, {"msg_id": "m-1"}, call_id="c-2")
    assert sent_res.success is True
    assert sent_res.stop_after_execution is True
