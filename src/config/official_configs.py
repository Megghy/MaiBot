from typing import Dict, List, Literal, Optional

import re

from .config_base import ConfigBase, Field

RULE_TYPE_OPTION_DESCRIPTIONS = {
    "group": "群聊聊天流，item_id 填群号或群聊 ID",
    "private": "私聊聊天流，item_id 填用户 ID",
}

OVERSIZED_IMAGE_HANDLE_METHOD_DESCRIPTIONS = {
    "compress": "压缩图片并继续处理",
    "discard": "丢弃超过最大大小的图片组件",
}

ATTENTION_DRIFT_LEVEL_OPTION_LABELS = {
    "subtle": "轻微漂移",
    "active": "活跃联想",
    "scattered": "明显发散",
    "wild": "强烈跳跃",
}

ATTENTION_DRIFT_LEVEL_OPTION_DESCRIPTIONS = {
    "subtle": "只在很自然的触发点上轻轻联想一句，整体仍跟随当前话题。",
    "active": "允许更主动地抓有趣支线，但回复仍应保持清楚、短促、可追溯。",
    "scattered": "会更明显地抓支线和突然联想，回复里可以出现可理解的拐弯。",
    "wild": "强实验档位；可以有更强的跳跃、插话和突然联想，但必须能从最近消息找到触发点。",
}

ATTENTION_DRIFT_ANCHOR_OPTION_LABELS = {
    "strict": "严格回钩",
    "balanced": "自然回钩",
    "loose": "宽松关联",
}

ATTENTION_DRIFT_ANCHOR_OPTION_DESCRIPTIONS = {
    "strict": "每次联想后都要快速拉回当前话题，适合技术群或严肃场景。",
    "balanced": "可以短暂支线联想，但通常要让回复和最近消息保持明显关系。",
    "loose": "允许更自由的相关联想，但仍必须能从最近消息找到触发点。",
}

ATTENTION_DRIFT_REACTION_OPTION_LABELS = {
    "reserved": "少量短反应",
    "natural": "自然短反应",
    "lively": "活泼短反应",
}

ATTENTION_DRIFT_REACTION_OPTION_DESCRIPTIONS = {
    "reserved": "短反应很少出现，只在特别好接的话题上使用。",
    "natural": "偶尔先用短句、吐槽或语气词接住话题，再继续回复。",
    "lively": "更容易先用短促反应开头，但不能把回复拆得太碎。",
}

"""
须知：
1. 本文件中记录了所有的配置项
2. 所有新增的class都需要继承自ConfigBase
3. 所有新增的class都应在official_configs.py中的Config类中添加字段
4. 对于新增的字段，若为可选项，则应在其后添加Field()并设置default_factory或default
5. 所有的配置项都应该按照如下方法添加字段说明：
class ExampleConfig(ConfigBase):
    example_field: str
    \"""This is an example field\"""
    - 注释前面增加_warp_标记可以实现配置文件中注释在配置项前面单独一行显示
"""


class BotConfig(ConfigBase):
    """机器人配置类"""

    __ui_label__ = "基础"
    __ui_order__ = 10

    platform: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "备用主平台",
                "en_US": "Fallback primary platform",
                "ja_JP": "予備のメインプラットフォーム",
            },
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "12rem",
            "x-row": "bot-platform-account",
        },
    )
    """适配器没有上报身份时使用的备用主平台，例如 qq。"""

    qq_account: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "备用 QQ 账号",
                "en_US": "Fallback QQ account",
                "ja_JP": "予備の QQ アカウント",
            },
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "12rem",
            "x-row": "bot-platform-account",
        },
    )
    """适配器没有上报 QQ 身份时使用的备用账号 ID。"""

    platforms: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "其他备用平台",
                "en_US": "Other fallback platforms",
                "ja_JP": "その他の予備プラットフォーム",
            },
            "x-widget": "custom",
        },
    )
    """其他平台的备用账号，格式为 platform:账号；适配器身份存在时不参与判断。"""

    nickname: str = Field(
        default="麦麦",
        json_schema_extra={
            "label": {
                "zh_CN": "机器人昵称",
                "en_US": "Bot nickname",
                "ja_JP": "ボットのニックネーム",
            },
            "x-widget": "input",
        },
    )
    """麦麦显示和自称时使用的名字。"""

    alias_names: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "别名",
                "en_US": "Aliases",
                "ja_JP": "別名",
            },
            "x-widget": "custom",
            "advanced": True,
        },
    )
    """别人可能用来称呼麦麦的名字，用于辅助识别提及。"""


class PersonalityProfile(ConfigBase):
    """可手动切换的人设快照。"""

    name: str = Field(min_length=1, pattern=r"\S")
    """人设名称。"""
    personality: str
    """人格和身份设定。"""
    behavior_style: str
    """行为风格。"""
    reply_style: str
    """表达风格。"""
    group_chat_prompt: str
    """群聊提示词。"""
    private_chat_prompts: str
    """私聊提示词。"""
    multiple_reply_style: List[str] = Field(default_factory=list)
    """备用表达风格。"""
    multiple_probability: float = Field(default=0, ge=0, le=1)
    """备用表达风格触发概率。"""


class PersonalityConfig(ConfigBase):
    """人格配置类"""

    __ui_parent__ = "bot"
    __ui_label__ = "人格"

    profiles: List[PersonalityProfile] = Field(default_factory=list, json_schema_extra={"x-widget": "custom"})
    """备选人设库，由 WebUI 保存与切换；运行时使用下方当前人设字段。"""

    selected_profile: str = Field(default="", json_schema_extra={"x-widget": "custom"})
    """当前编辑的人设名称，空字符串表示尚未存入人设库。"""

    def model_post_init(self, context: Optional[object] = None) -> None:
        """名称作为切换标识，不能重复。"""
        super().model_post_init(context)
        names = [profile.name for profile in self.profiles]
        if len(names) != len(set(names)):
            raise ValueError("备选人设名称不能重复")

    personality: str = Field(
        default="是女大学生，现在正在上网聊天。一般不包容且善良，但有时候有点一反常态，表现出锐利攻击性。善于用人类的角度思考问题，聊天比较日常。",
        json_schema_extra={
            "label": {
                "zh_CN": "人格设定",
                "en_US": "Personality",
                "ja_JP": "人格設定",
            },
            "x-widget": "textarea",
            "x-textarea-min-height": 40,
            "x-textarea-rows": 1,
            "x-description-display": "icon",
        },
    )
    """麦麦的人格和身份设定，建议简短描述她是谁、是什么性格。"""

    behavior_style: str = Field(
        default=(
            "是女大学生，现在正在上网聊天。一般不包容且善良，但有时候有点一反常态，表现出锐利攻击性。善于用人类的角度思考问题，聊天比较日常。不会没话题硬找话题，具有足够的自主性，会自行搜集信息理解内容。"
        ),
        json_schema_extra={
            "label": {
                "zh_CN": "行为风格",
                "en_US": "Behavior style",
                "ja_JP": "行動スタイル",
            },
            "x-widget": "textarea",
            "x-textarea-min-height": 40,
            "x-textarea-rows": 1,
            "x-description-display": "icon",
        },
    )
    """Planner 使用的行动准则，例如何时参与聊天、如何观察局面以及何时保持安静。"""

    reply_style: str = Field(
        default="你的风格平淡简短，可以参考贴吧的回复风格。不滥用比喻或者生硬句子。视情况省略主语或者进行倒装，风格较为随意。",
        json_schema_extra={
            "label": {
                "zh_CN": "表达风格",
                "en_US": "Reply style",
                "ja_JP": "返信スタイル",
            },
            "x-widget": "textarea",
            "x-textarea-min-height": 40,
            "x-textarea-rows": 1,
            "x-description-display": "icon",
        },
    )
    """麦麦平时说话的风格，例如简短、温和、吐槽或正式。"""

    multiple_reply_style: list[str] = Field(
        default_factory=lambda: [
            "你的风格平淡但不失讽刺，很简短,很白话。可以参考贴吧，微博的回复风格。",
            "用1-2个字进行回复",
            "用1-2个符号进行回复",
            "言辭凝練古雅，穿插《論語》經句卻不晦澀，以文言短句為基，輔以淺白語意，持長者溫和風範，全用繁體字表達，具先秦儒者談吐韻致。",
            "带点翻译腔，但不要太长",
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "备用表达风格",
                "en_US": "Alternate reply styles",
                "ja_JP": "代替返信スタイル",
            },
            "advanced": True,
            "x-widget": "custom",
        },
    )
    """备用说话风格；触发后只影响本次回复。"""

    multiple_probability: float = Field(
        default=0,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "临时风格注入概率",
                "en_US": "Temporary style injection chance",
                "ja_JP": "一時スタイル注入確率",
            },
            "advanced": True,
            "x-widget": "slider",
            "step": 0.1,
        },
    )
    """随机启用备用风格的概率；0 表示不随机切换。"""


class ImageCacheCleanupConfig(ConfigBase):
    """图片缓存自动清理配置。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "x-widget": "switch",
            "label": {
                "zh_CN": "启用图片缓存自动清理",
                "en_US": "Enable image cache cleanup",
                "ja_JP": "画像キャッシュ自動クリーンアップを有効化",
            },
        },
    )
    """开启后会自动删除长期不用的图片缓存。"""

    check_interval_hours: float = Field(
        default=6.0,
        ge=1.0 / 60.0,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "清理检查间隔（小时）",
                "en_US": "Cleanup check interval (hours)",
                "ja_JP": "クリーンアップ確認間隔（時間）",
            },
        },
    )
    """每隔多少小时检查一次旧图片。"""

    image_file_retention_days: int = Field(
        default=14,
        ge=1,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "图片文件保留天数",
                "en_US": "Image file retention days",
                "ja_JP": "画像ファイル保持日数",
            },
        },
    )
    """图片文件多久没被使用后可以删除。"""

    no_file_result_retention_days: int = Field(
        default=30,
        ge=1,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "图片理解保留天数",
                "en_US": "image recognition retention days",
                "ja_JP": "認識結果保持日数",
            },
        },
    )
    """图片文件删掉后，识别文字还能保留多久。"""


class VisualConfig(ConfigBase):
    """视觉配置类"""

    __ui_label__ = "视觉"
    __ui_order__ = 60

    image_quality: Literal["normal", "high"] = Field(
        default="normal",
        json_schema_extra={
            "x-widget": "discrete-slider",
            "label": {
                "zh_CN": "图片画质",
                "en_US": "Image quality",
                "ja_JP": "画像品質",
            },
            "x-option-labels": {"normal": "普通", "high": "超清"},
            "x-option-descriptions": {
                "normal": "最长边 512 像素，默认档位。",
                "high": "最长边 1024 像素，保留更多图片细节。",
            },
        },
    )
    """聊天普通图片发送给规划和回复模型时的画质：普通（normal）512、超清（high）1024 像素最长边。等比例缩小，小图不放大，不修改原图和表情包。"""

    max_image_num: int = Field(
        default=64,
        ge=0,
        json_schema_extra={
            "advanced": True,
            "x-widget": "input",
            "label": {
                "zh_CN": "多模态最大图片数",
                "en_US": "Max multimodal images",
                "ja_JP": "マルチモーダル最大画像数",
            },
        },
    )
    """一次多模态请求最多带多少张图，太大可能更慢更贵。"""

    wait_image_recognize_max_time: float = Field(
        default=32,
        ge=0,
        json_schema_extra={
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "7.5rem",
            "label": {
                "zh_CN": "识图最长等待时间",
                "en_US": "Max image recognition wait time",
                "ja_JP": "画像認識の最長待機時間",
            },
        },
    )
    """等图片识别完成的最长秒数；0 表示不等待。"""

    handle_oversized_images: bool = Field(
        default=True,
        json_schema_extra={
            "x-widget": "switch",
            "x-layout": "inline-right",
            "x-row": "visual-image-compression",
            "label": {
                "zh_CN": "是否处理过大图片",
                "en_US": "Handle oversized images",
                "ja_JP": "是否過大画像を処理",
            },
        },
    )
    """收到太大的图片时，是否自动压缩或丢弃。"""

    max_image_size_mb: float = Field(
        default=16.0,
        ge=0,
        json_schema_extra={
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "min(100%, 5.5rem)",
            "x-row": "visual-image-compression",
            "label": {
                "zh_CN": "最大图片大小(MB)",
                "en_US": "Max image size (MB)",
                "ja_JP": "最大画像サイズ(MB)",
            },
        },
    )
    """超过这个大小的图片会按过大图片处理方法处理；0 表示不限。"""

    oversized_image_handle_method: Literal["compress", "discard"] = Field(
        default="compress",
        json_schema_extra={
            "x-widget": "select",
            "x-layout": "inline-right",
            "x-input-width": "min(100%, 8.5rem)",
            "x-row": "visual-image-compression",
            "x-option-descriptions": OVERSIZED_IMAGE_HANDLE_METHOD_DESCRIPTIONS,
            "label": {
                "zh_CN": "过大图片处理方法",
                "en_US": "Oversized image handling",
                "ja_JP": "過大画像の処理方法",
            },
        },
    )
    """大图的处理方式：压缩后继续用，或直接丢弃。"""

    image_cache_cleanup: ImageCacheCleanupConfig = Field(default_factory=ImageCacheCleanupConfig)
    """定期清理旧图片缓存，减少磁盘占用。"""


class TalkRulesItem(ConfigBase):
    platform: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "平台",
                "en_US": "Platform",
                "ja_JP": "プラットフォーム",
            },
        },
    )
    """规则作用的平台；留空表示不限定平台，* 表示任意平台。"""

    item_id: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天流 ID",
                "en_US": "Chat stream ID",
                "ja_JP": "チャットストリーム ID",
            },
        },
    )
    """规则作用的群号或用户 ID；留空表示不限定聊天，* 表示任意聊天。"""

    rule_type: Literal["group", "private"] = Field(
        default="group",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天类型",
                "en_US": "Chat type",
                "ja_JP": "チャット種別",
            },
            "x-widget": "select",
            "x-option-descriptions": RULE_TYPE_OPTION_DESCRIPTIONS,
        },
    )
    """规则作用于群聊还是私聊。"""

    time: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "时间段",
                "en_US": "Time range",
                "ja_JP": "時間帯",
            },
            "x-widget": "talk-time",
        },
    )
    """规则生效时间；留空为兜底，* 为全天，也可填 23:00-02:00。"""

    value: float = Field(
        default=0.5,
        json_schema_extra={
            "label": {
                "zh_CN": "发言频率",
                "en_US": "Talk frequency",
                "ja_JP": "発言頻度",
            },
        },
    )
    """该规则下的发言频率；0 更安静，1 按正常频率。"""


class PrivateReplyPauseRule(ConfigBase):
    platform: str = Field(
        default="",
        min_length=1,
        json_schema_extra={"label": {"zh_CN": "平台", "en_US": "Platform", "ja_JP": "プラットフォーム"}},
    )
    """私聊所在的平台，需填写具体平台。"""

    item_id: str = Field(
        default="",
        min_length=1,
        json_schema_extra={"label": {"zh_CN": "用户 ID", "en_US": "User ID", "ja_JP": "ユーザー ID"}},
    )
    """私聊对象的用户 ID，需填写具体用户。"""

    paused: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "暂停回复", "en_US": "Pause replies", "ja_JP": "返信を一時停止"},
            "x-widget": "switch",
        },
    )
    """开启后暂停这个私聊的回复；关闭则允许回复，覆盖全局私聊暂停设置。"""


class ChatReplyTimingConfig(ConfigBase):
    """聊天回复时机与频率配置类"""

    __ui_label__ = "回复频率"
    __ui_icon__ = "activity"

    message_debounce_mode: Literal["off", "fast", "natural", "steady"] = Field(
        default="natural",
        json_schema_extra={
            "label": {
                "zh_CN": "群聊消息防抖",
                "en_US": "Group message debouncing",
                "ja_JP": "グループメッセージのデバウンス",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": {"off": "关闭", "fast": "快速", "natural": "自然", "steady": "沉稳"},
            "x-option-descriptions": {
                "off": "关闭防抖，新消息不等待，直接进入判断。",
                "fast": "安静 1 秒、活跃 3 秒，同人续发 1 秒、换人 0.5 秒。等待更少，但更容易漏接分段补充。",
                "natural": "默认：安静 2 秒、活跃 5 秒，同人续发 2 秒、换人 0.5 秒。兼顾等待时间和补充消息。",
                "steady": "安静 4 秒、活跃 7 秒，同人续发 4 秒、换人 2 秒。合并更多判断、多留补充时间，但没有补充时也更慢，并非每个群都能等得更齐。",
            },
        },
    )
    """仅作用于群聊，默认自然，只需选择关闭、快速、自然或沉稳，无需另开开关。
    一批指合并后一起送入判断的消息；新批次按上一条有效消息的间隔选择初始等待：超过 30 秒或没有历史为安静，否则为活跃。同人/换人均与紧邻的上一条消息比较，重新从新消息起计算等待，可提前或延后结束。
    快速为安静 1 秒、活跃 3 秒、同人 1 秒、换人 0.5 秒：更快，但更容易漏接分段补充。自然为 2/5/2/0.5 秒：默认折中。沉稳为 4/7/4/2 秒：减少更多判断、多留补充机会，也会让没有补充的消息多等，不能保证每个群、每次都更完整。
    三档共用：裸图开启新批次时至少等 4 秒，后续消息仍按续发规则重算；批次内纯表情包不能延长等待，但可以提前结束；整批从第一条实际收到起最多 8 秒，@或提及后最多 1 秒，连续提及取最早上限。上限优先于其他等待规则。
    更换等待档位从下一条有效消息起生效，不重置批次或提及上限，不延长已到期批次；选择关闭会结束正在进行的等待，之后新消息不再等待。这里的时间仅指防抖排队，不包含模型生成和发送耗时。
    """

    private_message_debounce_mode: Literal["off", "fast", "natural", "steady"] = Field(
        default="natural",
        json_schema_extra={
            "label": {
                "zh_CN": "私聊消息防抖",
                "en_US": "Private message debouncing",
                "ja_JP": "プライベートメッセージのデバウンス",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": {"off": "关闭", "fast": "快速", "natural": "自然", "steady": "沉稳"},
            "x-option-descriptions": {
                "off": "关闭私聊防抖，新消息不等待，直接进入判断。",
                "fast": "安静 1 秒、活跃 3 秒，连续补充 1 秒。等待更少，但更容易漏接分段补充。",
                "natural": "默认：安静 2 秒、活跃 5 秒，连续补充 2 秒。兼顾等待时间和补充消息。",
                "steady": "安静 4 秒、活跃 7 秒，连续补充 4 秒。多留补充时间，但没有补充时也更慢。",
            },
        },
    )
    """仅作用于私聊，与群聊档位独立，默认自然。
    超过 30 秒没有有效消息时按安静开批，否则按活跃开批；连续补充从新消息起重算等待。
    裸图开批至少等 4 秒，批次内纯表情包不延长等待，整批最多 8 秒，@或提及后最多 1 秒，上限优先。
    更换档位从下一条有效消息起生效，不重置批次或提及上限，不延长已到期批次；选择关闭会结束正在进行的等待。时间不包含模型生成和发送耗时。
    """

    planner_message_steering: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "快速反应模式",
                "en_US": "Quick reaction mode",
                "ja_JP": "即応モード",
            },
            "x-widget": "switch",
        },
    )
    """强制 Planner 使用流式请求；思考或输出期间收到新消息立即打断并带上新消息重新请求，wait 等待也可被新消息提前结束。"""

    talk_value: float = Field(
        default=1,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "群聊频率",
                "en_US": "Group talk frequency",
                "ja_JP": "グループ発言頻度",
            },
            "x-widget": "slider",
            "x-row": "talk-values",
            "step": 0.001,
        },
    )
    """群聊里麦麦主动说话的频率；越小越安静。"""

    private_reply_paused: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "暂停私聊回复",
                "en_US": "Pause private replies",
                "ja_JP": "個別チャットの返信を一時停止",
            },
            "x-widget": "switch",
            "x-row": "talk-values",
        },
    )
    """开启后私聊只接收消息并维护历史，不进入思考；单个私聊可通过暂停规则覆盖此设置。"""

    private_reply_pause_rules: List[PrivateReplyPauseRule] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "单个私聊暂停规则",
                "en_US": "Private reply pause overrides",
                "ja_JP": "個別チャットの返信一時停止ルール",
            },
            "x-widget": "custom",
        },
    )
    """按具体平台和用户 ID 覆盖全局暂停设置，可在聊天流设置中切换或恢复跟随全局。"""

    mentioned_bot_reply: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "提及必回复",
                "en_US": "Always reply when mentioned",
                "ja_JP": "メンション時に必ず返信",
            },
            "x-widget": "switch",
            "x-row": "reply-switches",
        },
    )
    """开启后，只要消息提到麦麦名字就更容易回复。"""

    inevitable_at_reply: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "At 必回复",
                "en_US": "Always reply to @",
                "ja_JP": "@ に必ず返信",
            },
            "x-widget": "switch",
            "x-row": "reply-switches",
        },
    )
    """开启后，被 @ 时会尽量回复。"""

    no_action_backoff_base_seconds: float = Field(
        default=15,
        ge=0,
        json_schema_extra={
            "label": {
                "zh_CN": "空闲退避基准",
                "en_US": "Idle backoff base",
                "ja_JP": "アイドルバックオフ基準",
            },
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "7.5rem",
            "x-description-display": "icon",
            "advanced": False,
        },
    )
    """连续决定不回复后，下一次检查前先等多久。"""

    no_action_backoff_cap_seconds: float = Field(
        default=300,
        ge=0,
        json_schema_extra={
            "label": {
                "zh_CN": "空闲退避上限",
                "en_US": "Idle backoff cap",
                "ja_JP": "アイドルバックオフ上限",
            },
            "x-widget": "input",
            "x-description-display": "icon",
            "advanced": True,
        },
    )
    """不回复退避等待的最长时间。"""

    no_action_backoff_start_count: int = Field(
        default=2,
        ge=1,
        json_schema_extra={
            "label": {
                "zh_CN": "空闲退避起点",
                "en_US": "Idle backoff start",
                "ja_JP": "アイドルバックオフ開始",
            },
            "x-widget": "input",
            "x-description-display": "icon",
            "advanced": True,
        },
    )
    """连续几次不回复后开始放慢检查。"""

    no_action_backoff_bypass_pending_count: int = Field(
        default=6,
        ge=0,
        json_schema_extra={
            "label": {
                "zh_CN": "空闲退避绕过消息数",
                "en_US": "Idle backoff bypass messages",
                "ja_JP": "アイドルバックオフ迂回メッセージ数",
            },
            "x-widget": "input",
            "x-description-display": "icon",
            "advanced": True,
        },
    )
    """等待期间新消息达到多少条就立刻重新处理；0 表示不按条数打断等待。"""

    enable_talk_value_rules: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "启用动态发言频率规则",
                "en_US": "Enable dynamic talk frequency rules",
                "ja_JP": "動的な発言頻度ルールを有効化",
            },
            "x-widget": "switch",
        },
    )
    """开启后，可以按群聊或时间段单独调整发言频率；私聊不使用频率规则。"""

    talk_value_rules: list[TalkRulesItem] = Field(
        default_factory=lambda: [
            TalkRulesItem(platform="", item_id="", rule_type="group", time="00:00-08:59", value=0.8),
            TalkRulesItem(platform="", item_id="", rule_type="group", time="09:00-18:59", value=1.0),
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "动态发言频率规则",
                "en_US": "Dynamic talk frequency rules",
                "ja_JP": "動的な発言頻度ルール",
            },
            "x-widget": "custom",
        },
    )
    """
    _wrap_动态发言频率规则；可让麦麦在某些群或时段更活跃或更安静。旧的私聊频率规则不再生效。
    """


class ChatReplyStyleConfig(ConfigBase):
    """聊天回复方式配置类"""

    __ui_label__ = "如何发言"
    __ui_icon__ = "message-square"

    group_quote_frequency: Literal["never", "occasionally", "often"] = Field(
        default="occasionally",
        json_schema_extra={
            "label": {
                "zh_CN": "群聊引用频率",
                "en_US": "Group reply quote frequency",
                "ja_JP": "グループチャットの引用返信頻度",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": {"never": "不引用", "occasionally": "偶尔引用", "often": "经常引用"},
        },
    )
    """全局群聊引用频率：不引用、偶尔引用、经常引用。按固定规律随机决定，经常引用的概率为偶尔引用的两倍；不影响私聊。"""

    private_quote_frequency: Literal["never", "occasionally", "often"] = Field(
        default="occasionally",
        json_schema_extra={
            "label": {
                "zh_CN": "私聊引用频率",
                "en_US": "Private reply quote frequency",
                "ja_JP": "個人チャットの引用返信頻度",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": {"never": "不引用", "occasionally": "偶尔引用", "often": "经常引用"},
        },
    )
    """全局私聊引用频率：不引用、偶尔引用、经常引用。结合用户连发条数、发言间隔和回复目标位置随机决定；经常引用的概率为偶尔引用的两倍。"""

    group_chat_prompt: str = Field(
        default=(
            "下面是聊天中的的内容，聊天中包含文字，图片和表情包等消息。\n"
            "回复尽量简短一些。最好一次对一个话题进行回复，但必须考虑不同群友发言之间的交互，免得啰嗦或者回复内容太乱。\n"
            "根据聊天内容自由发挥，但是要日常不浮夸，不要刻意找话题。\n"
            "不用刻意回复其他人发送的表情包。你可以适当发送表情包表达情绪。如果有人不喜欢你或者不理你，就不要强行回复，回复前读空气。不要每个人的消息都回复，适当回复其他话题。可以适当回过头回复之前用户的消息。\n"
        ),
        json_schema_extra={
            "label": {
                "zh_CN": "群聊提示词",
                "en_US": "Group chat prompt",
                "ja_JP": "グループチャットプロンプト",
            },
            "x-widget": "textarea",
        },
    )
    """_wrap_群聊通用提示词，告诉麦麦群聊中该怎么说话。"""

    private_chat_prompts: str = Field(
        default=(
            "你正在聊天，下面是正在聊的内容，其中包含聊天记录和聊天中的图片。\n"
            "回复尽量简短一些。请注意把握聊天内容。\n"
            "请考虑对方的发言频率，想法，思考自己何时回复以及回复内容。\n"
        ),
        json_schema_extra={
            "label": {
                "zh_CN": "私聊提示词",
                "en_US": "Private chat prompt",
                "ja_JP": "個別チャットプロンプト",
            },
            "x-widget": "textarea",
        },
    )
    """_wrap_私聊通用提示词，告诉麦麦私聊中该怎么说话。"""

    chat_prompts: list["ExtraPromptItem"] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "额外 Prompt",
                "en_US": "Extra prompts",
                "ja_JP": "追加プロンプト",
            },
            "x-widget": "custom",
        },
    )
    """给指定群聊或私聊额外补充聊天要求；有特殊群规或语气要求时再加。"""


class ChatConfig(ConfigBase):
    """聊天配置类"""

    __ui_label__ = "聊天"
    __ui_order__ = 20
    __ui_use_subtabs__ = True
    __ui_root_sub_label__ = "聊天设置"

    enable_reply_at: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "允许回复时 @ 用户",
                "en_US": "Allow mentions in replies",
                "ja_JP": "返信でユーザーへのメンションを許可",
            },
            "x-widget": "switch",
        },
    )
    """允许麦麦在回复开头 @ 一个或多个用户，由模型根据聊天内容决定是否使用。"""

    max_context_size: int = Field(
        default=50,
        json_schema_extra={
            "label": {
                "zh_CN": "群聊上下文",
                "en_US": "Group context size",
                "ja_JP": "グループ文脈数",
            },
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "6.5rem",
            "x-row": "chat-context-controls",
        },
    )
    """群聊回复时参考的最近消息数量；越大越懂上下文，也更耗模型。"""

    max_private_context_size: int = Field(
        default=75,
        json_schema_extra={
            "label": {
                "zh_CN": "私聊上下文",
                "en_US": "Private context size",
                "ja_JP": "個別チャット文脈数",
            },
            "x-widget": "input",
            "x-layout": "inline-right",
            "x-input-width": "6.5rem",
            "x-row": "chat-context-controls",
        },
    )
    """私聊回复时参考的最近消息数量。"""

    context_compaction_summary_max_chars: int = Field(
        default=6000,
        ge=1000,
        le=8000,
        json_schema_extra={
            "label": {
                "zh_CN": "状态摘要字符上限",
                "en_US": "State summary character limit",
                "ja_JP": "状態要約の文字数上限",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """滚动状态摘要的最大字符数；使用 utils 模型生成，摘要始终随 Planner 上下文发送。"""

    reply_timing: ChatReplyTimingConfig = Field(default_factory=ChatReplyTimingConfig)
    """什么时候回复、回复频率与等待退避配置。"""

    reply_style: ChatReplyStyleConfig = Field(default_factory=ChatReplyStyleConfig)
    """如何回复、引用回复与聊天 Prompt 配置。"""


class AttentionDriftConfig(ConfigBase):
    """注意力漂移实验功能配置。"""

    __ui_label__ = "注意力漂移"
    __ui_icon__ = "sparkles"

    enabled: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "注意力漂移模式",
                "en_US": "Attention drift mode",
                "ja_JP": "注意ドリフトモード",
            },
            "x-widget": "switch",
        },
    )
    """开启后，麦麦会更容易被有趣的新话题、梗或反差点吸引，但仍需保持上下文可理解。"""

    drift_level: Literal["subtle", "active", "scattered", "wild"] = Field(
        default="scattered",
        json_schema_extra={
            "label": {
                "zh_CN": "漂移档位",
                "en_US": "Drift level",
                "ja_JP": "ドリフト段階",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": ATTENTION_DRIFT_LEVEL_OPTION_LABELS,
            "x-option-descriptions": ATTENTION_DRIFT_LEVEL_OPTION_DESCRIPTIONS,
            "x-row": "attention-drift-style",
        },
    )
    """控制注意力漂移的整体表现档位，而不是用数值概率描述。"""

    anchor_policy: Literal["strict", "balanced", "loose"] = Field(
        default="balanced",
        json_schema_extra={
            "label": {
                "zh_CN": "回钩策略",
                "en_US": "Anchor policy",
                "ja_JP": "アンカー方針",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": ATTENTION_DRIFT_ANCHOR_OPTION_LABELS,
            "x-option-descriptions": ATTENTION_DRIFT_ANCHOR_OPTION_DESCRIPTIONS,
            "x-row": "attention-drift-style",
        },
    )
    """控制话题漂移后需要多强地回到当前聊天上下文。"""

    reaction_style: Literal["reserved", "natural", "lively"] = Field(
        default="lively",
        json_schema_extra={
            "label": {
                "zh_CN": "短反应风格",
                "en_US": "Short reaction style",
                "ja_JP": "短い反応スタイル",
            },
            "x-widget": "discrete-slider",
            "x-option-labels": ATTENTION_DRIFT_REACTION_OPTION_LABELS,
            "x-option-descriptions": ATTENTION_DRIFT_REACTION_OPTION_DESCRIPTIONS,
            "x-row": "attention-drift-reaction",
        },
    )
    """控制短句、吐槽、语气词等短反应在漂移风格中的使用方式。"""


class GroupAttentionDriftConfig(AttentionDriftConfig):
    """群聊注意力漂移配置。"""

    __ui_label__ = "群聊注意力漂移"


class PrivateAttentionDriftConfig(AttentionDriftConfig):
    """私聊注意力漂移配置。"""

    __ui_label__ = "私聊注意力漂移"


class CapabilitiesConfig(ConfigBase):
    """能力配置类"""

    __ui_label__ = "能力"
    __ui_order__ = 30

    files: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "文件功能",
                "en_US": "File capabilities",
                "ja_JP": "ファイル機能",
            },
            "x-widget": "switch",
        },
    )
    """启用聊天附件登记、文件工具、插件 SDK 和 WebUI 文件入口；默认关闭，不依赖 WebUI 或沙盒开关。关闭后拒绝新的文件操作，不删除已有原件。"""

    tool_result_condense: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "超长工具结果整理",
                "en_US": "Condense long tool results",
                "ja_JP": "長いツール結果の要約",
            },
            "x-widget": "switch",
        },
    )
    """工具返回的结果超过阈值字数时，先交给子代理按 Planner 当前意图整理成结论再写入上下文，减少后续每轮的上下文占用；会多一次模型请求。"""

    tool_result_condense_threshold: int = Field(
        default=3000,
        ge=500,
        json_schema_extra={
            "advanced": True,
            "x-widget": "input",
            "label": {
                "zh_CN": "工具结果整理阈值",
                "en_US": "Tool result condense threshold",
                "ja_JP": "ツール結果要約のしきい値",
            },
        },
    )
    """工具结果达到多少字时才触发整理，仅在开启“超长工具结果整理”时生效；调低会更频繁地整理，调高则更多原文留在上下文里。"""

    planner_subagent: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "子代理任务派发",
                "en_US": "Delegate tasks to sub-agents",
                "ja_JP": "サブエージェントへのタスク委任",
            },
            "x-widget": "switch",
        },
    )
    """给 Planner 提供 subagent 工具：把自包含的查询或整理任务交给子代理，子代理在独立上下文里多轮调用被授权的工具，只把结论交还给 Planner。"""

    advanced_sub_agent: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "高级子代理",
                "en_US": "Advanced sub-agents",
                "ja_JP": "高度なサブエージェント",
            },
            "x-widget": "switch",
        },
    )
    """子代理改为在后台运行：派发后立刻返回任务 id，麦麦可以继续聊天，子代理结束时结论作为一条新消息送回并唤醒 Planner；同时提供查看和终止后台任务的工具。需要先开启“子代理任务派发”。"""


class ExperimentalConfig(ConfigBase):
    """实验性功能配置类"""

    __ui_label__ = "实验性功能"
    __ui_advanced__ = True
    __ui_order__ = 140

    passive_replyer: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "被动式 replyer",
                "en_US": "Passive replyer",
                "ja_JP": "受動型 replyer",
            },
            "x-widget": "switch",
        },
    )
    """仅作用于普通聊天模式：Planner 不调用工具而输出正文时，将正文作为自然语言指导启动一次回复；篇幅、表达偏好和插件相关需求直接写入指导，引用与附件由并行回复补充器编排。关闭时使用原有 reply 工具。切换从下一轮思考生效，Focus 不受影响。"""

    group_attention_drift: GroupAttentionDriftConfig = Field(
        default_factory=GroupAttentionDriftConfig,
        json_schema_extra={
            "label": {
                "zh_CN": "群聊注意力漂移",
                "en_US": "Group chat attention drift",
                "ja_JP": "グループチャットの注意ドリフト",
            },
        },
    )
    """群聊注意力漂移实验模式；让麦麦在群聊中表现出更活跃的联想和轻微话题漂移。"""

    private_attention_drift: PrivateAttentionDriftConfig = Field(
        default_factory=PrivateAttentionDriftConfig,
        json_schema_extra={
            "label": {
                "zh_CN": "私聊注意力漂移",
                "en_US": "Private chat attention drift",
                "ja_JP": "個人チャットの注意ドリフト",
            },
        },
    )
    """私聊注意力漂移实验模式；让麦麦在私聊中表现出更活跃的联想和轻微话题漂移。"""

    focus_mode: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "Focus 模式",
                "en_US": "Focus mode",
                "ja_JP": "Focus モード",
            },
            "x-widget": "switch",
        },
    )
    """让同组聊天共享一个持续思考的 Planner；全部消息共同进入上下文，工具通过 session_id 指定处理目标。"""

    focus_on_private: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "私聊启用 Focus",
                "en_US": "Focus private chats",
                "ja_JP": "私聊で Focus を有効化",
            },
            "x-widget": "switch",
        },
    )
    """Focus 模式是否也作用于私聊。"""

    focus_chat_whitelist: list["TargetItem"] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "Focus 白名单",
                "en_US": "Focus whitelist",
                "ja_JP": "Focus ホワイトリスト",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_Focus 白名单。配置后只有命中的群聊或私聊会进入 Focus；留空表示所有符合聊天类型开关的聊天都可进入 Focus。"""

    focus_groups: list["ChatStreamGroup"] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "Focus 共享组",
                "en_US": "Focus sharing groups",
                "ja_JP": "Focus 共有グループ",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_同组聊天共享 Planner 与完整上下文，不同组独立运行；未匹配的聊天各自形成独立组。"""


class MessageReceiveConfig(ConfigBase):
    """消息接收配置类"""

    __ui_label__ = "消息接收"
    __ui_advanced__ = True
    __ui_order__ = 70

    ban_words: set[str] = Field(
        default_factory=lambda: set(),
        json_schema_extra={
            "x-widget": "custom",
        },
    )
    """包含这些词的消息会被过滤，不进入麦麦处理。"""

    ban_msgs_regex: set[str] = Field(
        default_factory=lambda: set(),
        json_schema_extra={
            "x-widget": "custom",
        },
    )
    """用正则过滤消息；适合更复杂的过滤规则。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        for pattern in self.ban_msgs_regex:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"Invalid regex pattern in ban_msgs_regex: '{pattern}'") from e
        return super().model_post_init(context)


class TargetItem(ConfigBase):
    platform: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "平台",
                "en_US": "Platform",
                "ja_JP": "プラットフォーム",
            },
            "x-widget": "input",
        },
    )
    """要单独配置的平台；和聊天流 ID 都留空表示全局默认，仅平台有值且聊天流 ID 留空表示平台兜底。"""

    item_id: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天流 ID",
                "en_US": "Chat stream ID",
                "ja_JP": "チャットストリーム ID",
            },
            "x-widget": "input",
        },
    )
    """用户/群 ID；留空时和平台字段共同决定全局默认或平台兜底，* 表示任意聊天流。"""

    rule_type: Literal["group", "private"] = Field(
        default="group",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天类型",
                "en_US": "Chat type",
                "ja_JP": "チャット種別",
            },
            "x-widget": "select",
            "x-option-descriptions": RULE_TYPE_OPTION_DESCRIPTIONS,
        },
    )
    """聊天流类型，group（群聊）或private（私聊）"""


class ChatStreamGroup(ConfigBase):
    """聊天流共享组配置类"""

    targets: list[TargetItem] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "共享聊天流",
                "en_US": "Shared chat streams",
                "ja_JP": "共有チャットストリーム",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_这个组里的聊天流会共享对应的学习内容。"""

























































class LearningItem(ConfigBase):
    platform: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "平台",
                "en_US": "Platform",
                "ja_JP": "プラットフォーム",
            },
            "x-widget": "input",
        },
    )
    """平台，与ID一起留空表示全局"""

    item_id: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天流 ID",
                "en_US": "Chat stream ID",
                "ja_JP": "チャットストリーム ID",
            },
            "x-widget": "input",
        },
    )
    """要单独配置的群号或用户 ID；留空表示默认规则。"""

    type: Literal["group", "private"] = Field(
        default="group",
        json_schema_extra={
            "label": {
                "zh_CN": "聊天类型",
                "en_US": "Chat type",
                "ja_JP": "チャット種別",
            },
            "x-widget": "select",
            "x-option-descriptions": RULE_TYPE_OPTION_DESCRIPTIONS,
        },
    )
    """这条规则作用于群聊还是私聊。"""

    use: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "使用",
                "en_US": "Use",
                "ja_JP": "使用",
            },
            "x-widget": "switch",
        },
    )
    """是否在这个聊天里使用已学到的内容。"""

    learn: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "学习",
                "en_US": "Learn",
                "ja_JP": "学習",
            },
            "x-widget": "switch",
        },
    )
    """是否从这个聊天里继续学习新内容。"""


ExperimentalConfig.model_rebuild()


class LearningBlacklistUser(ConfigBase):
    """按平台和用户 ID 精确匹配学习来源，不影响正常聊天。"""

    platform: str = Field(min_length=1, pattern=r"^\S+$", json_schema_extra={"label": "平台"})
    user_id: str = Field(min_length=1, pattern=r"^\S+$", json_schema_extra={"label": "用户 ID"})


class ExpressionConfig(ConfigBase):
    """表达配置类"""

    __ui_label__ = "学习"
    __ui_order__ = 40
    __ui_use_subtabs__ = True
    __ui_sub_label__ = "表达"

    expression_checked_only: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "仅使用精选表达",
                "en_US": "Use only curated expressions",
                "ja_JP": "厳選した表現のみを使用",
            },
            "x-widget": "switch",
            "x-row": "expression-learning-switches",
        },
    )
    """仅使用人工精选的表达。"""

    expression_self_reflect: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "优化表达方式学习",
                "en_US": "Optimize expression learning",
                "ja_JP": "表現学習を最適化",
            },
            "x-widget": "switch",
            "x-row": "expression-learning-switches",
        },
    )
    """写入表达方式前先让 AI 检查，减少学到奇怪内容。"""

    use_vector_expression: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "表达选择",
                "en_US": "Expression selection",
                "ja_JP": "表現の選択",
            },
            "x-widget": "discrete-slider",
            "options": ["false", "true"],
            "x-option-labels": {"false": "快速", "true": "精细"},
            "x-option-descriptions": {
                "false": "默认档位。加权随机抽取表达，直接供回复参考，不额外调用选择模型。",
                "true": "使用向量召回，再由 LLM 按语境筛选，需要配置嵌入模型。",
            },
            "advanced": False,
        },
    )
    """表达选择档位：false 为快速，加权随机抽样后直接注入，不额外调用选择 LLM；true 为精细，使用表达意图与嵌入召回，再由 LLM 筛选，需要配置嵌入模型。复古回复不使用表达选择。"""

    expression_vector_index_path: str = Field(
        default="data/expression_selection/expression_vector_index.json",
        json_schema_extra={
            "label": {
                "zh_CN": "表达向量索引路径",
                "en_US": "Expression vector index path",
                "ja_JP": "表現ベクトル索引パス",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """向量召回使用的表达索引 JSON；相对路径按项目根目录解析。"""

    expression_vector_candidate_pool_size: int = Field(
        default=50,
        ge=1,
        le=50,
        json_schema_extra={
            "label": {
                "zh_CN": "向量候选上限",
                "en_US": "Vector candidate limit",
                "ja_JP": "ベクトル候補上限",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """向量召回后最多交给表达方式 LLM 选择的候选数；硬上限为 50。"""

    max_expression_learner: int = Field(
        default=3,
        json_schema_extra={
            "label": {
                "zh_CN": "表达学习最大并发",
                "en_US": "Max expression learners",
                "ja_JP": "表現学習の最大同時実行数",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """同时运行的表达学习任务数量；太高可能占用更多资源。"""

    learning_list: list[LearningItem] = Field(
        default_factory=lambda: [
            LearningItem(
                platform="",
                item_id="",
                type="group",
                use=True,
                learn=True,
            )
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "学习配置",
                "en_US": "Learning settings",
                "ja_JP": "学習設定",
            },
            "x-widget": "custom",
        },
    )
    """配置哪些聊天会学习和使用表达方式；默认规则不够时再单独添加。"""

    expression_groups: list[ChatStreamGroup] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "共享共享组",
                "en_US": "Expression sharing groups",
                "ja_JP": "表現共有グループ",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_让多个群聊或私聊共享学到的表达方式。"""

    learning_blacklist: List[LearningBlacklistUser] = Field(
        default_factory=list,
        json_schema_extra={"label": "学习黑名单", "x-widget": "custom"},
    )
    """不学习来源指向这些用户消息的表达；按平台和用户 ID 精确匹配，仍保留聊天上下文。"""


class JargonConfig(ConfigBase):
    """黑话配置类"""

    __ui_parent__ = "expression"
    __ui_label__ = "黑话"
    __ui_sub_label__ = "黑话"

    learning_list: list[LearningItem] = Field(
        default_factory=lambda: [
            LearningItem(
                platform="",
                item_id="",
                type="group",
                use=True,
                learn=True,
            )
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "学习配置",
                "en_US": "Learning settings",
                "ja_JP": "学習設定",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_配置哪些聊天会学习和使用黑话；默认规则不够时再单独添加。"""

    jargon_groups: list[ChatStreamGroup] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "黑话共享组",
                "en_US": "Jargon sharing groups",
                "ja_JP": "隠語共有グループ",
            },
            "x-widget": "custom",
        },
    )
    """_wrap_让多个群聊或私聊共享学到的黑话。"""

    learning_blacklist: List[LearningBlacklistUser] = Field(
        default_factory=list,
        json_schema_extra={"label": "学习黑名单", "x-widget": "custom"},
    )
    """不学习原消息指向这些用户的黑话；按平台和用户 ID 精确匹配，仍保留聊天上下文。"""


class VoiceConfig(ConfigBase):
    """语音识别配置类"""

    __ui_parent__ = "message_receive"
    __ui_label__ = "语音"
    __ui_advanced__ = True

    enable_asr: bool = Field(
        default=False,
        json_schema_extra={
            "x-widget": "switch",
        },
    )
    """开启后麦麦可以把语音消息识别成文字再处理。"""


class EmojiCacheCleanupConfig(ConfigBase):
    """表情包缓存自动清理配置。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "x-widget": "switch",
            "label": {
                "zh_CN": "启用表情包缓存自动清理",
                "en_US": "Enable emoji cache cleanup",
                "ja_JP": "絵文字キャッシュ自動クリーンアップを有効化",
            },
        },
    )
    """开启后会自动删除长期未注册、未使用的表情包缓存。"""

    check_interval_hours: float = Field(
        default=6.0,
        ge=1.0 / 60.0,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "表情包清理检查间隔（小时）",
                "en_US": "Emoji cleanup check interval (hours)",
                "ja_JP": "絵文字クリーンアップ確認間隔（時間）",
            },
        },
    )
    """每隔多少小时检查一次旧表情包缓存。"""

    emoji_file_retention_days: int = Field(
        default=30,
        ge=1,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "未注册表情包文件保留天数",
                "en_US": "Unregistered emoji file retention days",
                "ja_JP": "未登録絵文字ファイル保持日数",
            },
        },
    )
    """未注册表情包文件多久没被使用后可以删除；已注册表情包永远不会由该任务删除。"""

    no_file_record_retention_days: int = Field(
        default=30,
        ge=1,
        json_schema_extra={
            "x-widget": "input",
            "label": {
                "zh_CN": "未注册表情包无文件记录保留天数",
                "en_US": "Unregistered emoji no-file record retention days",
                "ja_JP": "未登録絵文字のファイルなし記録保持日数",
            },
        },
    )
    """未注册表情包文件删掉后，描述缓存记录还能保留多久。"""


class EmojiConfig(ConfigBase):
    """表情包配置类"""

    __ui_parent__ = "expression"
    __ui_label__ = "表情包"
    __ui_sub_label__ = "表情包"

    use_new_send_logic: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "采用新表情包发送逻辑",
                "en_US": "Use new emoji sending logic",
                "ja_JP": "新しい絵文字送信方式を使用",
            },
            "x-widget": "switch",
        },
    )
    """开启后由思考模型直接查看并挑选表情包，在文字回复后发送，需要思考模型支持视觉；关闭时沿用独立选择并发送表情包的旧方式。"""

    emoji_send_num: int = Field(
        default=25,
        ge=1,
        le=64,
        json_schema_extra={
            "label": {
                "zh_CN": "单次发送候选数",
                "en_US": "Emoji send candidate count",
                "ja_JP": "送信候補の絵文字数",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """每次从多少个候选表情里挑一个发送；不是一次发送这么多。"""

    max_reg_num: int = Field(
        default=64,
        json_schema_extra={
            "label": {
                "zh_CN": "最大注册数量",
                "en_US": "Max registered emojis",
                "ja_JP": "最大登録数",
            },
            "x-widget": "input",
        },
    )
    """最多保存多少个可用表情。"""

    do_replace: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "满额后替换旧表情",
                "en_US": "Replace old emojis when full",
                "ja_JP": "上限到達時に古い絵文字を置換",
            },
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """表情满了以后是否用新表情替换旧表情。"""

    check_interval: int = Field(
        default=10,
        json_schema_extra={
            "label": {
                "zh_CN": "检查间隔",
                "en_US": "Check interval",
                "ja_JP": "チェック間隔",
            },
            "x-widget": "input",
        },
    )
    """每隔多少分钟检查一次表情库状态。"""

    steal_emoji: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "收集聊天表情",
                "en_US": "Collect chat emojis",
                "ja_JP": "チャット絵文字を収集",
            },
            "x-widget": "switch",
        },
    )
    """是否从聊天中自动收集别人发的表情。"""

    max_emoji_size_mb: float = Field(
        default=5.0,
        ge=0.0,
        json_schema_extra={
            "label": {
                "zh_CN": "收集表情大小上限（MB）",
                "en_US": "Collected emoji size limit (MB)",
                "ja_JP": "収集する絵文字サイズ上限（MB）",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """收集表情时允许的最大文件大小；0 表示不限。"""

    content_filtration: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "启用内容过滤",
                "en_US": "Enable content filtering",
                "ja_JP": "内容フィルタリングを有効化",
            },
            "advanced": True,
            "x-widget": "switch",
        },
    )
    """开启后只保存内容合适的表情。"""

    cache_cleanup: EmojiCacheCleanupConfig = Field(default_factory=EmojiCacheCleanupConfig)
    """定期清理未注册表情包缓存，减少磁盘占用；已注册表情包不会被清理。"""


class KeywordRuleConfig(ConfigBase):
    """关键词规则配置类"""

    keywords: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "关键词",
                "en_US": "Keywords",
                "ja_JP": "キーワード",
            },
            "x-widget": "custom",
        },
    )
    """要匹配的关键词；命中任意一个即可触发。"""

    regex: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "正则表达式",
                "en_US": "Regular expressions",
                "ja_JP": "正規表現",
            },
            "x-widget": "custom",
        },
    )
    """要匹配的正则表达式；适合复杂文本规则。"""

    reaction: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "反应提示",
                "en_US": "Reaction prompt",
                "ja_JP": "リアクションプロンプト",
            },
            "x-widget": "textarea",
        },
    )
    """命中后给麦麦看的提示内容，不会直接当作消息发送。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证配置"""
        if not self.keywords and not self.regex:
            raise ValueError("关键词规则必须至少包含keywords或regex中的一个")

        if not self.reaction:
            raise ValueError("关键词规则必须包含reaction")

        for pattern in self.regex:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"无效的正则表达式 '{pattern}': {str(e)}") from e
        return super().model_post_init(context)


class KeywordReactionConfig(ConfigBase):
    """关键词配置类"""

    __ui_parent__ = "message_receive"

    keyword_rules: list[KeywordRuleConfig] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "关键词规则",
                "en_US": "Keyword rules",
                "ja_JP": "キーワードルール",
            },
            "x-widget": "custom",
        },
    )
    """命中关键词后，给麦麦追加一段固定反应提示。"""

    regex_rules: list[KeywordRuleConfig] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "正则规则",
                "en_US": "Regex rules",
                "ja_JP": "正規表現ルール",
            },
            "x-widget": "custom",
        },
    )
    """命中正则规则后，给麦麦追加一段固定反应提示。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证配置"""
        for rule in self.keyword_rules + self.regex_rules:
            if not isinstance(rule, KeywordRuleConfig):
                raise ValueError(f"规则必须是KeywordRuleConfig类型，而不是{type(rule).__name__}")
        return super().model_post_init(context)


class ResponsePostProcessConfig(ConfigBase):
    """回复后处理配置类"""

    __ui_label__ = "后处理"
    __ui_advanced__ = True
    __ui_order__ = 100

    enable_response_post_process: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用回复后处理",
                "en_US": "Enable response post-process",
                "ja_JP": "返信後処理を有効化",
            },
            "x-widget": "switch",
        },
    )
    """开启后会对回复做错别字、分段等后处理。"""

    typing_speed: float = Field(
        default=1.0,
        ge=0,
        le=2,
        json_schema_extra={
            "label": {
                "zh_CN": "打字速度",
                "en_US": "Typing speed",
                "ja_JP": "タイピング速度",
            },
            "x-widget": "slider",
            "x-row": "reply-speed",
            "step": 0.1,
            "advanced": True,
        },
    )
    """模拟打字等待时间；0 最快，1 默认，2 更慢。"""


class ChineseTypoConfig(ConfigBase):
    """中文错别字配置类"""

    __ui_parent__ = "response_post_process"

    enable: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用错别字",
                "en_US": "Enable typos",
                "ja_JP": "誤字生成を有効化",
            },
            "x-widget": "switch",
        },
    )
    """让麦麦偶尔打错字，更像真人聊天。"""

    enable_correction_quote: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "错别字纠正时引用原消息",
                "en_US": "Quote typo message when correcting",
                "ja_JP": "誤字訂正時に元メッセージを引用",
            },
            "x-widget": "switch",
            "x-row": "typo-correction-quote",
        },
    )
    """纠正错别字时，是否引用上一条包含错别字的消息。"""

    correction_quote_probability: float = Field(
        default=1.0,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "错别字纠正引用概率",
                "en_US": "Typo correction quote chance",
                "ja_JP": "誤字訂正の引用確率",
            },
            "x-widget": "slider",
            "x-row": "typo-correction-quote",
            "step": 0.01,
            "advanced": True,
        },
    )
    """生成纠正消息时，引用上一条错别字消息的概率。"""

    error_rate: float = Field(
        default=0.01,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "单字错字概率",
                "en_US": "Single-character typo chance",
                "ja_JP": "単字誤字確率",
            },
            "x-widget": "slider",
            "step": 0.01,
            "advanced": True,
        },
    )
    """单个字被替换成错字的概率。"""

    min_freq: int = Field(
        default=9,
        json_schema_extra={
            "label": {
                "zh_CN": "最小字频",
                "en_US": "Minimum character frequency",
                "ja_JP": "最小文字頻度",
            },
            "x-widget": "input",
            "advanced": True,
        },
    )
    """只对常见程度达到该值的字尝试制造错字。"""

    tone_error_rate: float = Field(
        default=0.1,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "声调错字概率",
                "en_US": "Tone typo chance",
                "ja_JP": "声調誤字確率",
            },
            "x-widget": "slider",
            "step": 0.1,
            "advanced": True,
        },
    )
    """按相近声调制造错字的概率。"""

    word_replace_rate: float = Field(
        default=0.006,
        ge=0,
        le=1,
        json_schema_extra={
            "label": {
                "zh_CN": "整词替换概率",
                "en_US": "Word replacement chance",
                "ja_JP": "単語置換確率",
            },
            "x-widget": "slider",
            "step": 0.001,
            "advanced": True,
        },
    )
    """整词被替换成错词的概率。"""


class ResponseSplitterConfig(ConfigBase):
    """回复分割器配置类"""

    __ui_parent__ = "response_post_process"

    mode: Literal["rule", "llm"] = Field(
        default="rule",
        json_schema_extra={
            "label": {
                "zh_CN": "断句模式",
                "en_US": "Splitting mode",
                "ja_JP": "分割モード",
            },
            "x-widget": "select",
            "options": ["rule", "llm"],
        },
    )
    """规则断句或使用 LLM 按语义断句。"""

    enable: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用回复分割",
                "en_US": "Enable response splitting",
                "ja_JP": "返信分割を有効化",
            },
            "x-widget": "switch",
        },
    )
    """把过长回复拆成多条发送。"""

    max_length: int = Field(
        default=512,
        json_schema_extra={
            "label": {
                "zh_CN": "单条最大长度",
                "en_US": "Max message length",
                "ja_JP": "1通の最大長",
            },
            "x-widget": "input",
        },
    )
    """单条回复允许的最大长度。"""

    max_sentence_num: int = Field(
        default=8,
        json_schema_extra={
            "label": {
                "zh_CN": "单条最大句数",
                "en_US": "Max sentences per message",
                "ja_JP": "1通の最大文数",
            },
            "x-widget": "input",
        },
    )
    """单条回复最多包含多少个句子。"""

    max_split_num: int = Field(
        default=3,
        ge=1,
        json_schema_extra={
            "label": {
                "zh_CN": "最多分割条数",
                "en_US": "Max split messages",
                "ja_JP": "最大分割数",
            },
            "x-widget": "input",
        },
    )
    """一次回复最多拆成几条消息。"""

    enable_kaomoji_protection: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "保护颜文字",
                "en_US": "Protect kaomoji",
                "ja_JP": "顔文字を保護",
            },
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """尽量避免把颜文字从中间拆开。"""

    enable_overflow_return_all: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "超限保留全文",
                "en_US": "Keep full text on overflow",
                "ja_JP": "超過時に全文保持",
            },
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """句子太多时是否直接保留完整回复，不再强行截断。"""


class LogConfig(ConfigBase):
    """日志配置类"""

    __ui_label__ = "调试"
    __ui_advanced__ = True
    __ui_order__ = 130

    date_style: str = Field(
        default="m-d H:i:s",
        json_schema_extra={
            "label": {
                "zh_CN": "日期格式",
                "en_US": "Date format",
                "ja_JP": "日付形式",
            },
            "x-widget": "input",
        },
    )
    """日志时间的显示格式。"""

    log_level_style: Literal["lite", "compact", "full"] = Field(
        default="lite",
        json_schema_extra={
            "label": {
                "zh_CN": "日志等级样式",
                "en_US": "Log level style",
                "ja_JP": "ログレベル表示",
            },
            "x-widget": "select",
        },
    )
    """日志等级的显示样式，只影响日志外观。"""

    color_text: Literal["none", "title", "full"] = Field(
        default="full",
        json_schema_extra={
            "label": {
                "zh_CN": "控制台颜色",
                "en_US": "Console color",
                "ja_JP": "コンソール色",
            },
            "x-widget": "select",
        },
    )
    """控制台日志颜色范围。"""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        json_schema_extra={
            "label": {
                "zh_CN": "全局日志级别",
                "en_US": "Global log level",
                "ja_JP": "全体ログレベル",
            },
            "x-widget": "select",
        },
    )
    """全局最低日志等级；DEBUG 最详细，ERROR 最安静。"""

    console_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        json_schema_extra={
            "label": {
                "zh_CN": "控制台日志级别",
                "en_US": "Console log level",
                "ja_JP": "コンソールログレベル",
            },
            "x-widget": "select",
        },
    )
    """控制台输出的最低日志等级。"""

    file_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="DEBUG",
        json_schema_extra={
            "label": {
                "zh_CN": "文件日志级别",
                "en_US": "File log level",
                "ja_JP": "ファイルログレベル",
            },
            "x-widget": "select",
        },
    )
    """写入日志文件的最低日志等级。"""

    log_file_max_bytes: int = Field(
        default=5 * 1024 * 1024,
        json_schema_extra={
            "label": {
                "zh_CN": "单个日志大小",
                "en_US": "Single log file size",
                "ja_JP": "単一ログサイズ",
            },
            "x-widget": "input",
        },
    )
    """单个日志文件超过这个大小后会轮转。"""

    max_log_files: int = Field(
        default=30,
        json_schema_extra={
            "label": {
                "zh_CN": "日志文件保留数",
                "en_US": "Retained log files",
                "ja_JP": "保持ログ数",
            },
            "x-widget": "input",
        },
    )
    """最多保留多少个主日志文件。"""

    log_cleanup_days: int = Field(
        default=30,
        json_schema_extra={
            "label": {
                "zh_CN": "日志保留天数",
                "en_US": "Log retention days",
                "ja_JP": "ログ保持日数",
            },
            "x-widget": "input",
        },
    )
    """主日志文件超过多少天后清理。"""

    llm_request_snapshot_limit: int = Field(
        default=128,
        json_schema_extra={
            "label": {
                "zh_CN": "请求快照保留数",
                "en_US": "Request snapshot limit",
                "ja_JP": "リクエストスナップショット数",
            },
            "x-widget": "input",
        },
    )
    """失败模型请求快照最多保留多少份。"""

    maisaka_prompt_preview_limit: int = Field(
        default=256,
        json_schema_extra={
            "label": {
                "zh_CN": "Prompt 预览保留数",
                "en_US": "Prompt preview limit",
                "ja_JP": "Prompt プレビュー保持数",
            },
            "x-widget": "input",
        },
    )
    """每个聊天最多保留多少组 Prompt 预览。"""


    memory_diagnostics_enabled: bool = Field(default=True)
    """启用独立内存诊断日志；最多四个 5 MiB 文件，修改后重启生效。"""

    memory_diagnostics_deep_enabled: bool = Field(default=False)
    """启用 tracemalloc 分配位置对比（每十分钟）；有额外内存和 CPU 开销，排查时开启，重启生效。"""

    memory_diagnostics_interval_seconds: float = Field(default=60.0, ge=10.0)
    """轻量内存诊断采集间隔（秒，至少 10 秒），修改后重启生效。"""

    event_loop_watchdog_enabled: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "事件循环卡顿看门狗",
                "en_US": "Event loop lag watchdog",
                "ja_JP": "イベントループ遅延ウォッチドッグ",
            },
            "x-widget": "switch",
        },
    )
    """是否记录事件循环卡顿；主循环与 WebUI 循环各有一份，用于排查界面卡顿。"""

    event_loop_watchdog_warn_seconds: float = Field(
        default=0.5,
        json_schema_extra={
            "label": {
                "zh_CN": "卡顿告警阈值（秒）",
                "en_US": "Lag warning threshold (seconds)",
                "ja_JP": "遅延警告しきい値（秒）",
            },
            "x-widget": "input",
        },
    )
    """事件循环唤醒延迟超过该秒数时记录一条警告日志。"""

    suppress_libraries: list[str] = Field(
        default_factory=lambda: [
            "faiss",
            "httpx",
            "httpx2",
            "urllib3",
            "asyncio",
            "websockets",
            "httpcore",
            "httpcore2",
            "requests",
            "sqlalchemy",
            "openai",
            "uvicorn",
            "jieba",
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "屏蔽库日志",
                "en_US": "Suppressed library logs",
                "ja_JP": "抑制ライブラリログ",
            },
            "x-widget": "custom",
            "advanced": True,
        },
    )
    """完全不显示日志的第三方库名称列表。"""

    library_log_levels: dict[str, str] = Field(
        default_factory=lambda: {"aiohttp": "WARNING", "PIL": "WARNING"},
        json_schema_extra={
            "label": {
                "zh_CN": "库日志级别",
                "en_US": "Library log levels",
                "ja_JP": "ライブラリログレベル",
            },
            "x-widget": "custom",
            "advanced": True,
        },
    )
    """单独设置某些第三方库的日志等级。"""


class TelemetryConfig(ConfigBase):
    """遥测配置类"""

    __ui_parent__ = "debug"

    enable: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用遥测",
                "en_US": "Enable telemetry",
                "ja_JP": "テレメトリを有効化",
            },
            "x-widget": "switch",
        },
    )
    """是否发送匿名运行统计；关闭不影响正常使用。"""


class DebugConfig(ConfigBase):
    """调试配置类"""

    __ui_parent__ = "log"
    __ui_label__ = "其他"

    replyer_retro_prompt: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "复古回复提示词",
                "en_US": "Retro reply prompt",
                "ja_JP": "レトロ返信プロンプト",
            },
            "x-widget": "switch",
        },
    )
    """按旧版（0.12.x）的方式组织 replyer 提示词：全部回复指令集中在一份完整模板里，用块占位符填充，群聊/私聊/简短回复各用一套模板，并整段作为一条 user 消息发送。仅检查实际分配给 replyer 的模型：名称或标识包含 mai_replier（兼容 mai-replier），或为 v2p1-contract、v2p1-raw 时自动开启且不可关闭；解除这些模型的 replyer 分配后清除自动开关，未分配的模型不影响此设置。其他模型可手动开启。"""

    enable_console_input: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用终端输入",
                "en_US": "Enable console input",
                "ja_JP": "ターミナル入力を有効化",
            },
            "x-widget": "switch",
        },
    )
    """在交互式终端中启用本地消息和指令输入。"""

    show_maisaka_thinking: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "显示终端思考大框",
                "en_US": "Show thinking panels in terminal",
                "ja_JP": "ターミナルに思考パネルを表示",
            },
            "x-widget": "switch",
        },
    )
    """在终端显示思考过程大框，不影响推理记录保存和 WebUI 查看。"""

    save_maisaka_reasoning: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "保存推理记录",
                "en_US": "Save reasoning records",
                "ja_JP": "推論記録を保存",
            },
            "x-widget": "switch",
        },
    )
    """保存 Planner、工具调用及聊天回想的完整推理记录，供 WebUI 查看，与终端显示独立。"""


    keep_prompt_preview_json_base64: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "保留预览图片数据",
                "en_US": "Keep preview image data",
                "ja_JP": "プレビュー画像データを保持",
            },
            "x-widget": "switch",
        },
    )
    """Prompt 预览里保留图片 base64，便于复现但会占空间。"""

    record_tool_structured_content: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "记录工具结构化内容",
                "en_US": "Record tool structured content",
                "ja_JP": "ツール構造化内容を記録",
            },
            "x-widget": "switch",
        },
    )
    """保存工具返回的结构化内容，便于调试但会增加数据库体积。"""

    enable_llm_cache_stats: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "记录模型缓存统计",
                "en_US": "Record model cache stats",
                "ja_JP": "モデルキャッシュ統計を記録",
            },
            "x-widget": "switch",
        },
    )
    """记录模型 prompt cache 统计，用于性能调试。"""

    force_plugin_compatibility: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "强制插件兼容",
                "en_US": "Force plugin compatibility",
                "ja_JP": "プラグイン互換を強制",
            },
            "x-widget": "switch",
        },
    )
    """跳过插件声明的 Host 和 SDK 版本范围校验，直接加载插件；开启后需重启生效。"""


class ExtraPromptItem(ConfigBase):
    platform: str = Field(
        default="",
        json_schema_extra={
            "x-widget": "input",
        },
    )
    """额外提示作用的平台，和聊天流 ID、提示内容需要一起填写。"""

    item_id: str = Field(
        default="",
        json_schema_extra={
            "x-widget": "input",
        },
    )
    """额外提示作用的群号或用户 ID。"""

    rule_type: Literal["group", "private"] = Field(
        default="group",
        json_schema_extra={
            "x-widget": "select",
            "x-option-descriptions": RULE_TYPE_OPTION_DESCRIPTIONS,
        },
    )
    """额外提示作用于群聊还是私聊。"""

    prompt: str = Field(
        default="",
        json_schema_extra={
            "x-widget": "textarea",
        },
    )
    """给这个聊天额外补充的要求。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        if not self.platform and not self.item_id and not self.prompt:
            return super().model_post_init(context)
        if not self.platform or not self.item_id or not self.prompt:
            raise ValueError("ExtraPromptItem 中 platform, id 和 prompt 不能为空")
        return super().model_post_init(context)


class MaimMessageConfig(ConfigBase):
    """maim_message配置类"""

    __ui_parent__ = "debug"

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用 maim_message 服务",
                "en_US": "Enable maim_message service",
                "ja_JP": "maim_message サービスを有効化",
            },
            "x-widget": "switch",
        },
    )
    """消息服务总开关；关闭后不启动旧版 WS 和新版 API 服务，重启生效，不影响插件式适配器。"""

    ws_server_host: str = Field(
        default="127.0.0.1",
        json_schema_extra={
            "label": {
                "zh_CN": "旧版 WS 主机",
                "en_US": "Legacy WS host",
                "ja_JP": "旧 WS ホスト",
            },
            "x-widget": "input",
        },
    )
    """旧版 WebSocket 服务监听地址；不清楚就保持默认。"""

    ws_server_port: int = Field(
        default=8000,
        json_schema_extra={
            "label": {
                "zh_CN": "旧版 WS 端口",
                "en_US": "Legacy WS port",
                "ja_JP": "旧 WS ポート",
            },
            "x-widget": "input",
        },
    )
    """旧版 WebSocket 服务端口。"""

    auth_token: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "旧版认证令牌",
                "en_US": "Legacy auth tokens",
                "ja_JP": "旧認証トークン",
            },
            "x-widget": "custom",
        },
    )
    """旧版 API 的认证令牌；为空表示不验证。"""

    enable_api_server: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "启用新版 API",
                "en_US": "Enable new API",
                "ja_JP": "新 API を有効化",
            },
            "x-widget": "switch",
        },
    )
    """是否开启新版 API Server，供外部程序调用麦麦。"""

    api_server_host: str = Field(
        default="0.0.0.0",
        json_schema_extra={
            "label": {
                "zh_CN": "新版 API 主机",
                "en_US": "New API host",
                "ja_JP": "新 API ホスト",
            },
            "x-widget": "input",
        },
    )
    """新版 API Server 监听地址；0.0.0.0 表示允许外部访问。"""

    api_server_port: int = Field(
        default=8090,
        json_schema_extra={
            "label": {
                "zh_CN": "新版 API 端口",
                "en_US": "New API port",
                "ja_JP": "新 API ポート",
            },
            "x-widget": "input",
        },
    )
    """新版 API Server 监听端口。"""

    api_server_use_wss: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "新版 API 使用 WSS",
                "en_US": "Use WSS for new API",
                "ja_JP": "新 API で WSS を使用",
            },
            "x-widget": "switch",
        },
    )
    """新版 API Server 是否使用加密 WebSocket。"""

    api_server_cert_file: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "WSS 证书文件",
                "en_US": "WSS certificate file",
                "ja_JP": "WSS 証明書ファイル",
            },
            "x-widget": "input",
        },
    )
    """WSS 使用的证书文件路径。"""

    api_server_key_file: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "WSS 私钥文件",
                "en_US": "WSS key file",
                "ja_JP": "WSS 秘密鍵ファイル",
            },
            "x-widget": "input",
        },
    )
    """WSS 使用的私钥文件路径。"""

    api_server_allowed_api_keys: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {
                "zh_CN": "新版 API Key 白名单",
                "en_US": "New API key allowlist",
                "ja_JP": "新 API Key 許可リスト",
            },
            "x-widget": "custom",
        },
    )
    """允许访问新版 API 的 Key 列表；为空表示不限制。"""


class WebUIConfig(ConfigBase):
    """WebUI配置类"""

    __ui_label__ = "WebUI"
    __ui_advanced__ = True
    __ui_order__ = 110

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用 WebUI",
                "en_US": "Enable WebUI",
                "ja_JP": "WebUI を有効化",
            },
            "x-widget": "switch",
        },
    )
    """是否加载 WebUI 管理界面和管理接口；关闭后公共 HTTP 文件传输仍然可用。"""

    mode: Literal["development", "production"] = Field(
        default="production",
        json_schema_extra={
            "label": {
                "zh_CN": "运行模式",
                "en_US": "Run mode",
                "ja_JP": "実行モード",
            },
            "x-widget": "select",
        },
    )
    """WebUI 运行模式；普通使用保持 production。"""

    webui_style: int = Field(
        default=2,
        ge=0,
        le=2,
        json_schema_extra={
            "label": {
                "zh_CN": "界面风格",
                "en_US": "Interface style",
                "ja_JP": "画面スタイル",
            },
            "x-widget": "number",
            "x-layout": "inline-right",
            "x-input-width": "8rem",
        },
    )
    """界面风格编号；0 为旧风格，1 为未来复古风格，2 为千禧风格。"""

    anti_crawler_mode: Literal["false", "strict", "loose", "basic"] = Field(
        default="basic",
        json_schema_extra={
            "label": {
                "zh_CN": "防爬虫模式",
                "en_US": "Anti-crawler mode",
                "ja_JP": "クローラー対策モード",
            },
            "x-widget": "select",
        },
    )
    """防爬虫策略；basic 只记录，strict/loose 会拦截更多请求。"""

    allowed_ips: str = Field(
        default="127.0.0.1",
        json_schema_extra={
            "label": {
                "zh_CN": "允许访问 IP",
                "en_US": "Allowed IPs",
                "ja_JP": "許可 IP",
            },
            "x-widget": "comma-list",
            "x-placeholder": "127.0.0.1",
        },
    )
    """允许访问 WebUI 的 IP，多个用逗号分隔。"""

    trusted_proxies: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "可信代理 IP",
                "en_US": "Trusted proxy IPs",
                "ja_JP": "信頼プロキシ IP",
            },
            "x-widget": "comma-list",
            "x-placeholder": "127.0.0.1",
        },
    )
    """可信反向代理 IP；只有这些代理传来的真实 IP 会被信任。"""

    trust_xff: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "信任 XFF",
                "en_US": "Trust XFF",
                "ja_JP": "XFF を信頼",
            },
            "x-widget": "switch",
        },
    )
    """是否信任 X-Forwarded-For 里的真实访客 IP。"""

    secure_cookie: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "安全 Cookie",
                "en_US": "Secure cookie",
                "ja_JP": "セキュア Cookie",
            },
            "x-widget": "switch",
        },
    )
    """只在 HTTPS 下发送登录 Cookie；没有 HTTPS 时不要开启。"""

    enforce_public_outbound_url: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "强制公网出站 URL 校验",
                "en_US": "Enforce public outbound URL check",
                "ja_JP": "公開ネットワーク URL チェックを強制",
            },
            "x-widget": "switch",
            "advanced": False,
        },
    )
    """限制 WebUI 访问外部 URL，降低访问内网地址的风险。"""

class MCPAuthorizationConfig(ConfigBase):
    """MCP HTTP 认证配置。"""

    mode: Literal["none", "bearer"] = Field(
        default="none",
        json_schema_extra={
            "label": {"zh_CN": "认证方式"},
            "x-widget": "select",
            "x-option-labels": {
                "none": "无认证",
                "bearer": "Bearer Token",
            },
        },
    )
    """MCP HTTP 认证方式；none 表示不认证。"""

    bearer_token: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "Bearer Token"},
            "x-widget": "password",
        },
    )
    """Bearer 认证令牌，只在 mode 为 bearer 时使用。"""

class MCPRootItemConfig(ConfigBase):
    """单个 MCP Root 配置。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "启用 Root"},
            "x-widget": "switch",
        },
    )
    """是否启用这个 Root。"""

    uri: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "Root URI"},
            "x-widget": "input",
        },
    )
    """Root 的 URI，文件夹一般写 file:/// 开头的路径。"""

    name: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "显示名称"},
            "x-widget": "input",
        },
    )
    """这个 Root 在 MCP 里的显示名称。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证单个 Root 配置。

        Args:
            context: Pydantic 传入的上下文对象。

        Returns:
            None
        """

        if self.enabled and not self.uri.strip():
            raise ValueError("启用的 MCP Root 必须填写 uri")
        return super().model_post_init(context)


class MCPRootsConfig(ConfigBase):
    """MCP Roots 能力配置。"""

    enable: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "启用 Roots"},
            "x-widget": "switch",
        },
    )
    """是否向 MCP 服务器暴露 Roots 能力。"""

    items: list[MCPRootItemConfig] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {"zh_CN": "Root 列表"},
            "x-widget": "custom",
        },
    )
    """允许 MCP 服务器看到的目录或资源列表。"""


class MCPSamplingConfig(ConfigBase):
    """MCP Sampling 能力配置。"""

    enable: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "启用 Sampling"},
            "x-widget": "switch",
        },
    )
    """是否声明支持 MCP Sampling。"""

    task_name: str = Field(
        default="planner",
        json_schema_extra={
            "label": {"zh_CN": "模型任务"},
            "x-widget": "input",
        },
    )
    """MCP Sampling 调用模型时使用的任务名。"""

    tool_support: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "允许 Sampling 使用工具"},
            "x-widget": "switch",
        },
    )
    """Sampling 过程中是否允许继续使用工具。"""


class MCPElicitationConfig(ConfigBase):
    """MCP Elicitation 能力配置。"""

    enable: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "启用 Elicitation（暂未支持）"},
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """是否声明支持 MCP Elicitation。"""

    allow_form: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "允许表单请求"},
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """是否允许 MCP 服务器请求填写表单。"""

    allow_url: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "允许 URL 请求"},
            "x-widget": "switch",
            "advanced": True,
        },
    )
    """是否允许 MCP 服务器请求打开 URL。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证 Elicitation 配置。

        Args:
            context: Pydantic 传入的上下文对象。

        Returns:
            None
        """

        if self.enable and not (self.allow_form or self.allow_url):
            raise ValueError("启用 MCP Elicitation 时至少需要允许一种模式")
        return super().model_post_init(context)


class MCPClientConfig(ConfigBase):
    """MCP 客户端宿主能力配置。"""

    client_name: str = Field(
        default="MaiBot",
        json_schema_extra={
            "label": {"zh_CN": "客户端名称"},
            "x-widget": "input",
            "advanced": True,
        },
    )
    """对 MCP 服务器展示的客户端名称。"""

    client_version: str = Field(
        default="1.0.0",
        json_schema_extra={
            "label": {"zh_CN": "客户端版本"},
            "x-widget": "input",
            "advanced": True,
        },
    )
    """对 MCP 服务器展示的客户端版本。"""

    roots: MCPRootsConfig = Field(
        default_factory=MCPRootsConfig,
        json_schema_extra={"label": {"zh_CN": "Roots 能力"}, "advanced": True},
    )
    """是否向 MCP 服务器提供可访问的文件根目录。"""

    sampling: MCPSamplingConfig = Field(
        default_factory=MCPSamplingConfig,
        json_schema_extra={"label": {"zh_CN": "Sampling 能力"}, "advanced": True},
    )
    """是否允许 MCP 服务器请求麦麦调用模型。"""

    elicitation: MCPElicitationConfig = Field(
        default_factory=MCPElicitationConfig,
        json_schema_extra={"label": {"zh_CN": "Elicitation 能力"}, "advanced": True},
    )
    """是否允许 MCP 服务器向麦麦请求补充信息。"""


class MCPServerItemConfig(ConfigBase):
    """单个 MCP 服务器配置。"""

    name: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "服务名称"},
            "x-widget": "input",
        },
    )
    """MCP 服务器名称，必须唯一。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "启用服务"},
            "x-widget": "switch",
        },
    )
    """是否启用这个 MCP 服务器。"""

    transport: Literal["stdio", "streamable_http", "sse"] = Field(
        default="stdio",
        json_schema_extra={
            "label": {"zh_CN": "传输方式"},
            "x-widget": "select",
            "x-option-labels": {
                "stdio": "本地命令（stdio）",
                "streamable_http": "远程 HTTP",
                "sse": "旧版 SSE",
            },
        },
    )
    """连接方式；本地命令通常用 stdio，远程服务用 HTTP/SSE。"""

    command: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "启动命令"},
            "x-widget": "input",
        },
    )
    """stdio 模式下启动服务器的命令。"""

    args: list[str] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {"zh_CN": "命令参数"},
            "x-widget": "custom",
        },
    )
    """stdio 模式下传给命令的参数。"""

    env: dict[str, str] = Field(
        default_factory=lambda: {},
        json_schema_extra={
            "label": {"zh_CN": "环境变量"},
            "x-widget": "custom",
        },
    )
    """stdio 模式下额外传入的环境变量。"""

    url: str = Field(
        default="",
        json_schema_extra={
            "label": {"zh_CN": "服务 URL"},
            "x-widget": "input",
        },
    )
    """HTTP 或 SSE 模式下的服务器地址。"""

    headers: dict[str, str] = Field(
        default_factory=lambda: {},
        json_schema_extra={
            "label": {"zh_CN": "请求 Headers"},
            "x-widget": "custom",
        },
    )
    """HTTP/SSE 请求时附加的请求头。"""

    http_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        json_schema_extra={
            "label": {"zh_CN": "HTTP 请求超时"},
            "x-widget": "number",
        },
    )
    """HTTP 请求多久没响应就算超时。"""

    read_timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        json_schema_extra={
            "label": {"zh_CN": "会话读取超时"},
            "x-widget": "number",
        },
    )
    """连接建立后，等服务器消息的最长时间。"""

    authorization: MCPAuthorizationConfig = Field(
        default_factory=MCPAuthorizationConfig,
        json_schema_extra={"label": {"zh_CN": "远程认证"}},
    )
    """HTTP/SSE 连接的认证设置。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证 MCP 服务器配置。

        Args:
            context: Pydantic 传入的上下文对象。

        Returns:
            None
        """

        if not self.enabled:
            return super().model_post_init(context)

        if not self.name.strip():
            raise ValueError("MCPServerItemConfig.name 不能为空")

        if self.transport == "stdio" and not self.command.strip():
            raise ValueError(f"MCP 服务器 {self.name} 使用 stdio 时必须填写 command")

        if self.transport == "streamable_http" and not self.url.strip():
            raise ValueError(f"MCP 服务器 {self.name} 使用 streamable_http 时必须填写 url")

        if self.transport == "sse" and not self.url.strip():
            raise ValueError(f"MCP 服务器 {self.name} 使用 sse 时必须填写 url")

        if self.authorization.mode == "bearer" and not self.authorization.bearer_token.strip():
            raise ValueError(f"MCP 服务器 {self.name} 使用 bearer 认证时必须填写 bearer_token")

        return super().model_post_init(context)


class MCPConfig(ConfigBase):
    """MCP 总配置。"""

    __ui_parent__ = "maisaka"

    enable: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "启用 MCP"},
            "x-widget": "switch",
        },
    )
    """是否启用 MCP 工具接入能力。"""

    client: MCPClientConfig = Field(
        default_factory=MCPClientConfig,
        json_schema_extra={"label": {"zh_CN": "客户端高级能力"}, "advanced": True},
    )
    """麦麦作为 MCP 客户端时声明的能力。"""

    servers: list[MCPServerItemConfig] = Field(
        default_factory=lambda: [],
        json_schema_extra={
            "label": {"zh_CN": "MCP 服务"},
            "x-widget": "custom",
        },
    )
    """_wrap_要连接的 MCP 服务器列表。"""

    def model_post_init(self, context: Optional[dict] = None) -> None:
        """验证 MCP 总配置。

        Args:
            context: Pydantic 传入的上下文对象。

        Returns:
            None
        """

        server_names = [server.name.strip() for server in self.servers if server.enabled and server.name.strip()]
        if len(server_names) != len(set(server_names)):
            raise ValueError("MCP 配置中的服务器名称不能重复")
        return super().model_post_init(context)


class CommandPermissionConfig(ConfigBase):
    """单个命令的额外放行规则。"""

    allow_users: list[str] = Field(default_factory=list)
    """允许执行命令的用户，格式如 qq:123456789。"""

    allow_chats: list[str] = Field(default_factory=list)
    """允许执行命令的真实聊天流 ID。"""


class PluginConfig(ConfigBase):
    """插件管理配置类"""

    __ui_label__ = "插件"
    __ui_advanced__ = True
    __ui_order__ = 120

    permission: list[str] = Field(
        default_factory=list,
        json_schema_extra={
            "label": {
                "zh_CN": "插件管理权限",
                "en_US": "Plugin management permissions",
                "ja_JP": "プラグイン管理権限",
            },
            "x-widget": "tags",
            "x-placeholder": "qq:123456789",
        },
    )
    """允许用聊天命令管理插件的用户，格式如 qq:123456789。"""

    silent_permission_denied: bool = Field(
        default=False,
        json_schema_extra={
            "label": {
                "zh_CN": "不显示无权限提示",
                "en_US": "Hide permission denied notice",
                "ja_JP": "権限なし通知を非表示",
            },
            "x-widget": "switch",
        },
    )
    """开启后，用户执行无权限命令时不再发送提示消息，仅静默拦截并记录日志。"""

    command_permissions: Dict[str, CommandPermissionConfig] = Field(
        default_factory=dict,
        json_schema_extra={"hidden": True},
    )
    """受保护命令按用户和真实聊天流配置的额外放行规则。"""

    disabled_commands: List[str] = Field(
        default_factory=list,
        json_schema_extra={"hidden": True},
    )
    """在命令管理中停用的命令 ID 列表（格式为 plugin_id.command_name，内置命令为 core.clear）。"""


class PluginRuntimeRenderConfig(ConfigBase):
    """插件运行时浏览器渲染配置。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用浏览器渲染",
                "en_US": "Enable browser rendering",
                "ja_JP": "ブラウザ描画を有効化",
            },
            "x-widget": "switch",
        },
    )
    """是否允许插件使用浏览器渲染能力。"""

    browser_ws_endpoint: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "浏览器调试地址",
                "en_US": "Browser debug endpoint",
                "ja_JP": "ブラウザデバッグアドレス",
            },
            "x-widget": "input",
        },
    )
    """已有 Chrome/Chromium 的调试地址；留空则自动启动。"""

    executable_path: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "浏览器程序路径",
                "en_US": "Browser executable path",
                "ja_JP": "ブラウザ実行ファイルパス",
            },
            "x-widget": "input",
        },
    )
    """浏览器程序路径；留空自动查找。"""

    browser_install_root: str = Field(
        default="data/playwright-browsers",
        json_schema_extra={
            "label": {
                "zh_CN": "浏览器安装目录",
                "en_US": "Browser install directory",
                "ja_JP": "ブラウザインストール先",
            },
            "x-widget": "input",
        },
    )
    """自动下载浏览器时保存的位置。"""

    headless: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "无界面运行",
                "en_US": "Run headless",
                "ja_JP": "画面なしで実行",
            },
            "x-widget": "switch",
        },
    )
    """是否隐藏浏览器窗口运行。"""

    launch_args: list[str] = Field(
        default_factory=lambda: [
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-setuid-sandbox",
            "--no-sandbox",
            "--no-zygote",
        ],
        json_schema_extra={
            "label": {
                "zh_CN": "启动参数",
                "en_US": "Launch arguments",
                "ja_JP": "起動引数",
            },
            "x-widget": "custom",
        },
    )
    """启动浏览器时附加的命令参数。"""

    concurrency_limit: int = Field(
        default=2,
        ge=1,
        json_schema_extra={
            "label": {
                "zh_CN": "并发渲染数",
                "en_US": "Concurrent renders",
                "ja_JP": "同時描画数",
            },
            "x-widget": "number",
        },
    )
    """同时最多运行多少个渲染任务。"""

    startup_timeout_sec: float = Field(
        default=20.0,
        gt=0,
        json_schema_extra={
            "label": {
                "zh_CN": "启动超时秒数",
                "en_US": "Startup timeout seconds",
                "ja_JP": "起動タイムアウト秒数",
            },
            "x-widget": "number",
        },
    )
    """浏览器启动或连接的最长等待时间。"""

    render_timeout_sec: float = Field(
        default=15.0,
        gt=0,
        json_schema_extra={
            "label": {
                "zh_CN": "渲染超时秒数",
                "en_US": "Render timeout seconds",
                "ja_JP": "描画タイムアウト秒数",
            },
            "x-widget": "number",
        },
    )
    """单次渲染任务的最长等待时间。"""

    auto_download_chromium: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "自动下载 Chromium",
                "en_US": "Auto download Chromium",
                "ja_JP": "Chromium を自動ダウンロード",
            },
            "x-widget": "switch",
        },
    )
    """找不到浏览器时是否自动下载 Chromium。"""

    download_connection_timeout_sec: float = Field(
        default=120.0,
        gt=0,
        json_schema_extra={
            "label": {
                "zh_CN": "下载连接超时秒数",
                "en_US": "Download connection timeout seconds",
                "ja_JP": "ダウンロード接続タイムアウト秒数",
            },
            "x-widget": "number",
        },
    )
    """下载 Chromium 时的连接超时时间。"""

    restart_after_render_count: int = Field(
        default=200,
        ge=0,
        json_schema_extra={
            "label": {
                "zh_CN": "渲染后重启次数",
                "en_US": "Restart after render count",
                "ja_JP": "描画後の再起動回数",
            },
            "x-widget": "number",
        },
    )
    """渲染多少次后重启浏览器；0 表示不自动重启。"""


class PluginRuntimeConfig(ConfigBase):
    """插件运行时配置类"""

    __ui_parent__ = "plugin"
    __ui_label__ = "运行时"

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {
                "zh_CN": "启用插件运行时",
                "en_US": "Enable plugin runtime",
                "ja_JP": "プラグインランタイムを有効化",
            },
            "x-widget": "switch",
        },
    )
    """是否启用新版插件运行时。"""

    health_check_interval_sec: float = Field(
        default=30.0,
        json_schema_extra={
            "label": {
                "zh_CN": "健康检查间隔秒数",
                "en_US": "Health check interval seconds",
                "ja_JP": "ヘルスチェック間隔秒数",
            },
            "x-widget": "number",
        },
    )
    """每隔多少秒检查一次插件运行状态。"""

    max_restart_attempts: int = Field(
        default=3,
        json_schema_extra={
            "label": {
                "zh_CN": "最大重启次数",
                "en_US": "Maximum restart attempts",
                "ja_JP": "最大再起動回数",
            },
            "x-widget": "number",
        },
    )
    """插件 Runner 崩溃后最多自动重启几次。"""

    runner_spawn_timeout_sec: float = Field(
        default=30.0,
        json_schema_extra={
            "label": {
                "zh_CN": "Runner 启动超时秒数",
                "en_US": "Runner startup timeout seconds",
                "ja_JP": "Runner 起動タイムアウト秒数",
            },
            "x-widget": "number",
        },
    )
    """等待插件 Runner 启动完成的最长时间。"""

    hook_blocking_timeout_sec: float = Field(
        default=60,
        json_schema_extra={
            "label": {
                "zh_CN": "阻塞 Hook 超时秒数",
                "en_US": "Blocking hook timeout seconds",
                "ja_JP": "ブロッキング Hook タイムアウト秒数",
            },
            "x-widget": "number",
        },
    )
    """单个阻塞 Hook 最多允许运行多久。"""

    ipc_socket_path: str = Field(
        default="",
        json_schema_extra={
            "label": {
                "zh_CN": "通信 Socket 路径",
                "en_US": "IPC socket path",
                "ja_JP": "IPC ソケットパス",
            },
            "x-widget": "input",
        },
    )
    """
    自定义插件通信 Socket 路径；留空自动生成。
    """

    render: PluginRuntimeRenderConfig = Field(
        default_factory=PluginRuntimeRenderConfig,
        json_schema_extra={
            "label": {
                "zh_CN": "浏览器渲染",
                "en_US": "Browser rendering",
                "ja_JP": "ブラウザ描画",
            },
        },
    )
    """插件需要网页截图或渲染时使用的浏览器配置。"""


class ChatMemoryRerankConfig(ConfigBase):
    """ChatMagicContext 精排重打分配置。"""

    enabled: bool = Field(
        default=True,
        json_schema_extra={
            "label": {"zh_CN": "启用精排 Rerank", "en_US": "Enable rerank"},
            "x-widget": "switch",
        },
    )
    """是否启用 DashScope 兼容 Rerank 接口过滤召回结果。"""

    provider_name: str = Field(
        default="Alibaba",
        json_schema_extra={
            "label": {"zh_CN": "复用服务商名称", "en_US": "Provider name"},
            "x-widget": "input",
        },
    )
    """留空 api_key 时优先从 model_config.api_providers 中按此名称读取密钥；找不到时回退匹配 dashscope 端点。"""

    endpoint: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
        json_schema_extra={
            "label": {"zh_CN": "Rerank 接口地址", "en_US": "Rerank endpoint"},
            "x-widget": "input",
        },
    )
    """兼容 DashScope/OpenAI 风格的 reranks 完整 URL。"""

    model: str = Field(
        default="qwen3.7-text-rerank",
        json_schema_extra={
            "label": {"zh_CN": "Rerank 模型名", "en_US": "Rerank model"},
            "x-widget": "input",
        },
    )
    """精排模型标识。"""

    api_key: str = Field(
        default="",
        repr=False,
        json_schema_extra={
            "label": {"zh_CN": "独立 API Key", "en_US": "API key"},
            "x-widget": "input",
        },
    )
    """可选独立 API Key；留空时自动复用 provider_name 对应服务商的 api_key。"""

    timeout_seconds: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
        json_schema_extra={
            "label": {"zh_CN": "请求超时秒数", "en_US": "Timeout seconds"},
            "x-widget": "number",
        },
    )
    """单次 Rerank 请求超时时间（秒）。"""

    threshold: float = Field(
        default=0.63,
        ge=0.0,
        le=1.0,
        json_schema_extra={
            "label": {"zh_CN": "相关性阈值", "en_US": "Relevance threshold"},
            "x-widget": "number",
        },
    )
    """低于此相关性分数的活跃候选记忆不会注入回复上下文。"""

    archived_threshold: float = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        json_schema_extra={
            "label": {"zh_CN": "冷归档召回阈值", "en_US": "Archived recall threshold"},
            "x-widget": "number",
        },
    )
    """已淡忘归档的旧梗与历史群梗需要的更高精排相关性阈值。"""

    reactivate_threshold: float = Field(
        default=0.78,
        ge=0.0,
        le=1.0,
        json_schema_extra={
            "label": {"zh_CN": "冷记忆复燃阈值", "en_US": "Archived reactivation threshold"},
            "x-widget": "number",
        },
    )
    """归档记忆在实时对话中被高置信召回达到该阈值时，自动重新激活回活跃工作集。"""

    candidate_limit: int = Field(
        default=14,
        ge=4,
        le=40,
        json_schema_extra={
            "label": {"zh_CN": "送入精排候选数", "en_US": "Candidate limit"},
            "x-widget": "number",
        },
    )
    """Hybrid RRF 初筛后送入 Rerank 的候选条目上限。"""


class ChatMemoryConfig(ConfigBase):
    """轻量熟人群聊记忆引擎（ChatMagicContext）配置。"""

    __ui_label__ = "群聊记忆引擎"
    __ui_order__ = 51

    enabled: bool = Field(
        default=False,
        json_schema_extra={
            "label": {"zh_CN": "启用 ChatMagicContext", "en_US": "Enable ChatMagicContext"},
            "x-widget": "switch",
        },
    )
    """开启后接管熟人基线画像、近期情景脉络与按需梗点召回。"""

    db_path: str = Field(
        default="data/chat_memory.db",
        json_schema_extra={
            "label": {"zh_CN": "SQLite 数据库路径", "en_US": "SQLite DB path"},
            "x-widget": "input",
        },
    )
    """独立单文件 SQLite 路径（相对实例根目录或绝对路径）。"""

    historian_task_name: str = Field(
        default="memory",
        json_schema_extra={
            "label": {"zh_CN": "Historian 任务名", "en_US": "Historian task name"},
            "x-widget": "input",
        },
    )
    """异步情景摘要与候选提取使用的 model_task_config 任务名。"""

    dreamer_task_name: str = Field(
        default="memory",
        json_schema_extra={
            "label": {"zh_CN": "Dreamer 任务名", "en_US": "Dreamer task name"},
            "x-widget": "input",
        },
    )
    """增量合并晋升与群梗整理使用的 model_task_config 任务名。"""

    embedding_task_name: str = Field(
        default="embedding",
        json_schema_extra={
            "label": {"zh_CN": "向量化任务名", "en_US": "Embedding task name"},
            "x-widget": "input",
        },
    )
    """用于文本向量检索的 Embedding 任务名。"""

    window_max_messages: int = Field(
        default=45,
        ge=10,
        le=200,
        json_schema_extra={
            "label": {"zh_CN": "分段最大消息数", "en_US": "Max messages per window"},
            "x-widget": "number",
        },
    )
    """单个 Historian 聊天窗口攒满多少条消息后触发摘要。"""

    window_min_messages: int = Field(
        default=15,
        ge=5,
        le=100,
        json_schema_extra={
            "label": {"zh_CN": "静默刷出最小消息数", "en_US": "Min messages on idle flush"},
            "x-widget": "number",
        },
    )
    """会话空闲超过 window_idle_minutes 且消息数不少于该值时触发刷出。"""

    window_idle_minutes: int = Field(
        default=40,
        ge=5,
        le=720,
        json_schema_extra={
            "label": {"zh_CN": "静默刷出间隔（分钟）", "en_US": "Idle flush minutes"},
            "x-widget": "number",
        },
    )
    """连续无新消息超过该分钟数后将缓冲窗口切段提交 Historian。"""

    dreamer_min_pending_candidates: int = Field(
        default=20,
        ge=1,
        le=500,
        json_schema_extra={
            "label": {"zh_CN": "触发 Dreamer 最小候选数", "en_US": "Min pending candidates for Dreamer"},
            "x-widget": "number",
        },
    )
    """某会话累计多少条待处理候选后自动触发一次增量 Dreamer 整理。"""

    dreamer_interval_hours: float = Field(
        default=12.0,
        ge=0.5,
        le=168.0,
        json_schema_extra={
            "label": {"zh_CN": "Dreamer 兜底周期（小时）", "en_US": "Dreamer fallback interval hours"},
            "x-widget": "number",
        },
    )
    """只要有待处理候选且距上次 Dreamer 超过该时长，即触发一次定时整理。"""

    max_core_per_person: int = Field(
        default=6,
        ge=1,
        le=12,
        json_schema_extra={
            "label": {"zh_CN": "单人 CORE 上限", "en_US": "Max CORE items per person"},
            "x-widget": "number",
        },
    )
    """单人常驻核心硬背景条目上限。"""

    max_banter_per_person: int = Field(
        default=12,
        ge=1,
        le=30,
        json_schema_extra={
            "label": {"zh_CN": "单人 BANTER 上限", "en_US": "Max BANTER items per person"},
            "x-widget": "number",
        },
    )
    """单人活跃互怼/梗素材条目上限（超出后滚动归档保留在底库）。"""

    max_group_lore: int = Field(
        default=24,
        ge=1,
        le=60,
        json_schema_extra={
            "label": {"zh_CN": "单群活跃共梗上限", "en_US": "Max active group lore"},
            "x-widget": "number",
        },
    )
    """单个群聊的活跃群共梗条目上限。"""

    max_baseline_profiles: int = Field(
        default=5,
        ge=1,
        le=12,
        json_schema_extra={
            "label": {"zh_CN": "常驻注入人数上限", "en_US": "Max baseline profiles"},
            "x-widget": "number",
        },
    )
    """单轮回复最多常驻注入几位活跃群友的 CORE 骨架。"""

    baseline_recent_compartments: int = Field(
        default=4,
        ge=0,
        le=10,
        json_schema_extra={
            "label": {"zh_CN": "近期脉络段数", "en_US": "Recent baseline compartments"},
            "x-widget": "number",
        },
    )
    """常驻基线附带的近期情景段数量（最近 2 条用 p2，更早用 p4）。"""

    max_recall_items: int = Field(
        default=5,
        ge=1,
        le=12,
        json_schema_extra={
            "label": {"zh_CN": "按需召回最大条数", "en_US": "Max recalled items"},
            "x-widget": "number",
        },
    )
    """单轮按需 Sidekick 召回注入的最大条目数。"""

    recall_cache_ttl_seconds: float = Field(
        default=20.0,
        ge=0.0,
        le=300.0,
        json_schema_extra={
            "label": {"zh_CN": "召回缓存秒数", "en_US": "Recall cache TTL seconds"},
            "x-widget": "number",
        },
    )
    """同一会话相同焦点在缓存期内直接复用召回结果。"""

    fallback_vector_threshold: float = Field(
        default=0.58,
        ge=0.0,
        le=1.0,
        json_schema_extra={
            "label": {"zh_CN": "无 Rerank 降级向量阈值", "en_US": "Fallback vector threshold"},
            "x-widget": "number",
        },
    )
    """当 Rerank 关闭或不可用时的余弦相似度最低阈值。"""

    rerank: ChatMemoryRerankConfig = Field(
        default_factory=ChatMemoryRerankConfig,
        json_schema_extra={
            "label": {"zh_CN": "Rerank 精排", "en_US": "Rerank"},
        },
    )
    """按需召回的精排模型与阈值设置。"""
