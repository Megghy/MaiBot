from datetime import datetime
from enum import Enum
from typing import Optional

from sqlalchemy import Boolean, Column, DateTime, Enum as SQLEnum, Float, Index, Integer, String, Text, UniqueConstraint
from sqlmodel import Field, LargeBinary, SQLModel

from src.files.models import FileAsset, FileBinding, FileParse  # noqa: F401 -- 注册文件服务模型


class ImageType(str, Enum):
    EMOJI = "emoji"
    IMAGE = "image"


class Messages(SQLModel, table=True):
    __tablename__ = "mai_messages"  # type: ignore
    __table_args__ = (Index("ix_mai_messages_platform_message_id", "platform", "message_id"),)

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 消息元数据
    message_id: str = Field(index=True, max_length=255)  # 消息id
    timestamp: datetime = Field(sa_column=Column(DateTime))  # 上游消息时间，保留原始精度
    received_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True, index=True))
    # 主程序实际接收时间，保留微秒；旧消息与出站消息不补造接收时间。
    platform: str = Field(index=True, max_length=100)  # 顶层平台字段
    account_id: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 机器人账号归属
    scope: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 路由作用域
    # 消息发送者信息
    user_id: str = Field(index=True, max_length=255)  # 发送者用户id
    user_nickname: str = Field(index=True, max_length=255)  # 发送者昵称
    user_cardname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 发送者备注名
    # 群聊信息（如果有）
    group_id: Optional[str] = Field(index=True, default=None, max_length=255, nullable=True)  # 群组id
    group_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 群组名称
    # 被提及/at字段
    is_mentioned: bool = Field(default=False)  # 被提及
    is_at: bool = Field(default=False)  # 被at

    # 消息内部元数据
    session_id: str = Field(index=True, max_length=255)  # 聊天会话id
    reply_to: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 回复的消息id
    is_emoji: bool = Field(default=False)  # 是否为表情包消息
    is_picture: bool = Field(default=False)  # 是否为图片消息
    is_command: bool = Field(default=False)  # 是否为命令
    is_notify: bool = Field(default=False)  # 是否为通知消息

    # 消息内容
    raw_content: bytes = Field(sa_column=Column(LargeBinary))  # msgpack后的原始消息内容
    processed_plain_text: Optional[str] = Field(default=None)  # 平面化处理后的纯文本消息

    # 其他配置
    additional_config: Optional[str] = Field(default=None)  # 额外配置，JSON格式存储
    reply_frequency: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    # 消息发生时当前会话的生效回复频率；无法解析时为空


class ModelTaskUsage(SQLModel, table=True):
    """模型任务的分钟级调用汇总，包含失败尝试，不保存请求内容。"""

    __tablename__ = "model_task_usage"  # type: ignore

    # 与历史数据及统计查询保持本地无时区时间，避免依赖 SQLModel 的默认 UTC 类型。
    bucket_time: datetime = Field(primary_key=True, index=True, sa_type=DateTime(timezone=False))
    task_name: str = Field(primary_key=True, max_length=100)
    model_name: str = Field(primary_key=True, max_length=255)
    model_identifier: str = Field(primary_key=True, max_length=255)
    provider_name: str = Field(primary_key=True, max_length=255)
    request_count: int = Field(default=0)
    failure_count: int = Field(default=0)
    success_duration: float = Field(default=0.0)


class ModelUsage(SQLModel, table=True):
    __tablename__ = "llm_usage"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 模型相关信息
    model_name: str = Field(index=True, max_length=255)  # 模型实际名称（供应商名称）
    model_assign_name: Optional[str] = Field(index=True, default=None, max_length=255)  # 模型分配名称（用户自定义名称）
    model_api_provider_name: str = Field(index=True, max_length=255)  # 模型API供应商名称

    # 请求相关信息
    session_id: str = Field(default="", index=True, max_length=255)  # 对应真实聊天流；非聊天上下文为空字符串
    task_name: Optional[str] = Field(default=None, index=True, max_length=100, nullable=True)  # 模型任务配置名称
    request_type: str = Field(max_length=50)  # 内部请求类型，记录哪种模块使用了此模型
    time_cost: float = Field(sa_column=Column(Float))  # 本次请求耗时，单位秒
    timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))  # 请求时间戳

    # Token使用情况
    prompt_tokens: int  # 提示词令牌数
    completion_tokens: int  # 完成词令牌数
    total_tokens: int  # 总令牌数
    prompt_cache_enabled: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default="0"),
    )  # 本次请求发生时是否启用了模型输入缓存计费
    prompt_cache_hit_tokens: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default="0"),
    )  # prompt cache 命中令牌数
    prompt_cache_miss_tokens: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default="0"),
    )  # prompt cache 未命中令牌数
    cost: float  # 本次请求的费用，单位元


class Images(SQLModel, table=True):
    """用于同时存储表情包和图片的数据库模型。"""

    __tablename__ = "images"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 元信息
    image_hash: str = Field(index=True, max_length=255)  # 图片哈希，使用sha256哈希值，亦作为图片唯一ID
    description: str  # 图片的描述
    full_path: str = Field(max_length=1024)  # 项目内相对路径 (包括文件名)
    image_type: ImageType = Field(sa_column=Column(SQLEnum(ImageType)), default=ImageType.EMOJI)
    """图片类型，例如 'emoji' 或 'image'"""

    query_count: int = Field(default=0)  # 被查询次数
    is_registered: bool = Field(default=False)  # 是否已经注册
    is_banned: bool = Field(default=False)  # 被手动禁用

    no_file_flag: bool = Field(default=False)  # 文件不存在标记，如果为True表示文件已经不存在，仅保留描述字段

    record_time: datetime = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 记录时间（数据库记录被创建的时间）
    register_time: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime, nullable=True)
    )  # 注册时间（被注册为可用表情包的时间）
    last_used_time: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))  # 上次使用时间

    vlm_processed: bool = Field(default=False)  # 是否已经过VLM处理


class ToolRecord(SQLModel, table=True):
    """存储工具调用记录"""

    __tablename__ = "tool_records"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 元信息
    tool_id: str = Field(index=True, max_length=255)  # 工具调用ID
    timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))  # 记录时间戳
    session_id: str = Field(index=True, max_length=255)  # 对应的 ChatSession session_id

    # 调用信息
    tool_name: str = Field(index=True, max_length=255)  # 工具名称
    tool_reasoning: Optional[str] = Field(default=None)  # 工具调用推理过程
    tool_data: Optional[str] = Field(default=None)  # 工具数据，JSON格式存储


class MaisakaMonitorEventRecord(SQLModel, table=True):
    """麦麦观察事件账本。"""

    __tablename__ = "maisaka_monitor_events"  # type: ignore
    __table_args__ = (
        Index("ix_maisaka_monitor_events_session_event", "session_id", "event_id"),
        Index("ix_maisaka_monitor_events_type_event", "event_type", "event_id"),
        Index("ix_maisaka_monitor_events_timestamp", "timestamp"),
        Index("ix_maisaka_monitor_events_created_at", "created_at"),
    )

    event_id: Optional[int] = Field(default=None, primary_key=True)
    event_type: str = Field(max_length=100)
    session_id: str = Field(default="", max_length=255)
    timestamp: float = Field(sa_column=Column(Float, nullable=False))
    schema_version: int = Field(default=1, sa_column=Column(Integer, nullable=False, server_default="1"))
    payload_json: str = Field(sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime))




class OneTimeMaintenanceTask(SQLModel, table=True):
    """一次性数据库维护任务状态。"""

    __tablename__ = "one_time_maintenance_tasks"  # type: ignore

    task_name: str = Field(primary_key=True, max_length=100)
    phase: str = Field(max_length=50)
    status: str = Field(max_length=50)
    cursor_id: int = Field(default=0)
    stats_json: str = Field(default="{}", sa_column=Column(Text, nullable=False))
    last_error: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    completed_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))
    updated_at: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))


class StatisticsAggregationCursor(SQLModel, table=True):
    """统计汇总增量游标。"""

    __tablename__ = "statistics_aggregation_cursors"  # type: ignore

    source_name: str = Field(primary_key=True, max_length=100)
    last_processed_id: int = Field(default=0)
    updated_at: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))


class StatisticsMessageHourly(SQLModel, table=True):
    """按小时聚合的消息统计。"""

    __tablename__ = "statistics_message_hourly"  # type: ignore
    __table_args__ = (
        UniqueConstraint("bucket_time", "chat_id", name="uq_statistics_message_hourly_bucket_chat"),
        Index("ix_statistics_message_hourly_bucket_time", "bucket_time"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    bucket_time: datetime = Field(sa_column=Column(DateTime, nullable=False))
    chat_id: str = Field(max_length=255)
    chat_name: str = Field(max_length=255)
    chat_type: str = Field(max_length=20)
    message_count: int = Field(default=0)
    latest_timestamp: datetime = Field(sa_column=Column(DateTime, nullable=False))


class StatisticsToolHourly(SQLModel, table=True):
    """按小时聚合的工具调用统计。"""

    __tablename__ = "statistics_tool_hourly"  # type: ignore
    __table_args__ = (
        UniqueConstraint("bucket_time", "tool_name", name="uq_statistics_tool_hourly_bucket_tool"),
        Index("ix_statistics_tool_hourly_bucket_time", "bucket_time"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    bucket_time: datetime = Field(sa_column=Column(DateTime, nullable=False))
    tool_name: str = Field(max_length=255)
    call_count: int = Field(default=0)


class StatisticsModelHourly(SQLModel, table=True):
    """按小时聚合的模型调用统计。"""

    __tablename__ = "statistics_model_hourly"  # type: ignore
    __table_args__ = (
        UniqueConstraint(
            "bucket_time",
            "request_type",
            "model_name",
            "provider_name",
            name="uq_statistics_model_hourly_bucket_request_model_provider",
        ),
        Index("ix_statistics_model_hourly_bucket_time", "bucket_time"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    bucket_time: datetime = Field(sa_column=Column(DateTime, nullable=False))
    request_type: str = Field(max_length=100)
    module_name: str = Field(max_length=100)
    provider_name: str = Field(max_length=255)
    model_name: str = Field(max_length=255)
    request_count: int = Field(default=0)
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    total_tokens: int = Field(default=0)
    cost: float = Field(default=0.0)
    time_cost_sum: float = Field(default=0.0)
    time_cost_sq_sum: float = Field(default=0.0)


class OnlineTime(SQLModel, table=True):
    """
    用于存储在线时长记录的模型。
    """

    __tablename__ = "online_time"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))  # 时间戳
    duration_minutes: int = Field()  # 时长，单位秒
    start_timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime))  # 上线时间
    end_timestamp: datetime = Field(sa_column=Column(DateTime))  # 下线时间


class PersonInfo(SQLModel, table=True):
    """存储个人信息的模型"""

    __tablename__ = "person_info"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    is_known: bool = Field(default=False)  # 是否为已知人
    person_id: str = Field(unique=True, index=True, max_length=255)  # 人员ID
    person_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 人员名称
    name_reason: Optional[str] = Field(default=None, nullable=True)  # 名称原因

    # 身份元数据
    platform: str = Field(index=True, max_length=100)  # 平台名称
    user_id: str = Field(index=True, max_length=255)  # 用户ID
    user_nickname: str = Field(index=True, max_length=255)  # 用户昵称
    group_cardname: Optional[str] = Field(
        default=None, nullable=True
    )  # 群昵称 (JSON, [{"group_id": str, "group_cardname": str}])

    # 印象
    memory_points: Optional[str] = Field(default=None, nullable=True)  # 记忆要点，JSON格式存储

    # 认识次数和时间
    know_counts: int = Field(default=0)  # 认识次数
    first_known_time: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime, nullable=True)
    )  # 首次认识时间
    last_known_time: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))  # 最后认识时间


class ChatSession(SQLModel, table=True):
    """存储聊天会话的模型"""

    __tablename__ = "chat_sessions"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    session_id: str = Field(unique=True, index=True, max_length=255)  # 聊天会话ID

    created_timestamp: datetime = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 创建时间
    last_active_timestamp: Optional[datetime] = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 最后活跃时间

    # 身份元数据
    user_id: Optional[str] = Field(index=True, max_length=255, nullable=True)  # 用户ID
    user_nickname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 私聊用户昵称
    user_cardname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 私聊用户群名片/备注
    group_id: Optional[str] = Field(index=True, default=None, max_length=255, nullable=True)  # 群组id
    group_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 群组名称
    platform: str = Field(index=True, max_length=100)  # 会话所在平台
    account_id: Optional[str] = Field(default=None, index=True, max_length=255, nullable=True)  # 平台账号 ID
    scope: Optional[str] = Field(default=None, index=True, max_length=255, nullable=True)  # 路由作用域


class BotPlatformAccount(SQLModel, table=True):
    """适配器实际上报的 Bot 平台账号。"""

    __tablename__ = "bot_platform_accounts"  # type: ignore
    __table_args__ = (
        UniqueConstraint("platform", "account_id", name="uq_bot_platform_accounts_platform_account"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    platform: str = Field(index=True, max_length=100)
    account_id: str = Field(index=True, max_length=255)
    disabled: bool = Field(default=False, index=True)
    first_seen_at: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, nullable=False))
    last_seen_at: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True, nullable=False))
    disabled_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))
    last_source: str = Field(default="", max_length=32)
    last_adapter_id: Optional[str] = Field(default=None, max_length=255, nullable=True)
    last_plugin_id: Optional[str] = Field(default=None, max_length=255, nullable=True)
    last_gateway_name: Optional[str] = Field(default=None, max_length=255, nullable=True)
