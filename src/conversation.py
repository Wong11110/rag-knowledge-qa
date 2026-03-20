"""
对话记忆管理
实现多轮对话的上下文保持，让 LLM 能理解指代和上下文

为什么需要对话记忆：
- 用户说"它的作者是谁"，需要知道"它"指的是什么
- LLM 每次调用都是无状态的，需要把历史对话一起发送
- 但 token 有限，不能无限堆积历史，需要做裁剪
"""
from dataclasses import dataclass, field
from collections import OrderedDict

from config.settings import settings
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Message:
    """单条消息"""
    role: str        # "user" 或 "assistant"
    content: str


@dataclass
class Conversation:
    """单个会话"""
    conversation_id: str
    messages: list[Message] = field(default_factory=list)
    max_turns: int = settings.MAX_HISTORY_TURNS

    def add_user_message(self, content: str) -> None:
        """添加用户消息"""
        self.messages.append(Message(role="user", content=content))
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        """添加助手消息"""
        self.messages.append(Message(role="assistant", content=content))
        self._trim()

    def get_history(self) -> list[dict]:
        """
        获取对话历史（OpenAI messages 格式）

        Returns:
            [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def get_context_summary(self) -> str:
        """
        将对话历史压缩为摘要字符串
        用于在 prompt 中提供对话上下文

        Returns:
            格式化的对话摘要
        """
        if not self.messages:
            return ""

        lines = []
        for msg in self.messages[-6:]:  # 只取最近 3 轮
            role_label = "用户" if msg.role == "user" else "助手"
            # 截断过长的消息
            content = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            lines.append(f"{role_label}: {content}")

        return "\n".join(lines)

    def clear(self) -> None:
        """清空对话历史"""
        self.messages.clear()

    def _trim(self) -> None:
        """裁剪对话历史，保持在最大轮数以内"""
        # 每轮 = 1 user + 1 assistant = 2 条消息
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            # 保留最新的消息
            self.messages = self.messages[-max_messages:]


class ConversationManager:
    """
    会话管理器
    管理多个独立会话，支持按 conversation_id 隔离

    使用 LRU 策略自动清理过期会话，避免内存无限增长
    """

    def __init__(self, max_conversations: int = 100):
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()
        self._max_conversations = max_conversations

    def get_or_create(self, conversation_id: str) -> Conversation:
        """获取或创建会话"""
        if conversation_id in self._conversations:
            # 移到末尾（LRU）
            self._conversations.move_to_end(conversation_id)
            return self._conversations[conversation_id]

        # 创建新会话
        conv = Conversation(conversation_id=conversation_id)
        self._conversations[conversation_id] = conv

        # LRU 淘汰
        while len(self._conversations) > self._max_conversations:
            oldest_id, _ = self._conversations.popitem(last=False)
            logger.info(f"LRU 淘汰会话: {oldest_id}")

        return conv

    def delete(self, conversation_id: str) -> bool:
        """删除指定会话"""
        if conversation_id in self._conversations:
            del self._conversations[conversation_id]
            return True
        return False

    def list_conversations(self) -> list[str]:
        """列出所有会话 ID"""
        return list(self._conversations.keys())

    @property
    def count(self) -> int:
        return len(self._conversations)
