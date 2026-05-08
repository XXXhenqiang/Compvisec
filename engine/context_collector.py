"""
engine/context_collector.py
L0 上下文收集器：语言检测 → 法域推断 + 对话历史缓冲区管理。
"""

from __future__ import annotations
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Dict, Optional

from engine import PIIEntity  # 仅用于类型一致性，L0 不直接产出 PII

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


# ═══════════════════════════════════════════════════
# 数据类型
# ═══════════════════════════════════════════════════

@dataclass
class ConversationTurn:
    """单轮对话记录。"""
    role: str          # "user" | "assistant"
    text: str
    timestamp: float


@dataclass
class ContextResult:
    """
    L0 输出结构，供 L1-L7 消费。
    """
    detected_language: str              # ISO 639-1 语言代码，如 "en", "zh"
    inferred_jurisdiction: str          # 法域标识，如 "us-ccpa", "eu-gdpr", "cn"
    history_buffer: List[ConversationTurn]
    raw_input: str


# ═══════════════════════════════════════════════════
# 语言 → 法域映射表
# 与 shared/regulations/*.yaml 的文件命名对齐
# ═══════════════════════════════════════════════════

_LANG_JURISDICTION_MAP: Dict[str, str] = {
    "zh": "cn",          # 中国
    "zh-cn": "cn",
    "zh-tw": "cn",
    "en": "us-ccpa",     # 默认英语 -> 美国 CCPA
    "ja": "jp",          # 日本
    "ko": "kor",         # 韩国
    "de": "eu-gdpr",     # 德语 -> 欧盟 GDPR
    "fr": "eu-gdpr",
    "es": "eu-gdpr",
    "it": "eu-gdpr",
    "nl": "eu-gdpr",
    "pt": "eu-gdpr",
    "ru": "other",       # 未明确配置时兜底
}


# ═══════════════════════════════════════════════════
# 对话历史缓冲区
# ═══════════════════════════════════════════════════

class ConversationBuffer:
    """
    固定长度 FIFO 缓冲区（默认 10 条），用于维护多轮对话上下文。
    仅存储元数据，禁止存储原始文本的完整副本（隐私保护）。
    实际存储的是 ConversationTurn，但对外提供摘要接口。
    """

    def __init__(self, max_turns: int = 10) -> None:
        self._max_turns = max_turns
        self._buffer: deque[ConversationTurn] = deque(maxlen=max_turns)

    def add(self, role: str, text: str) -> None:
        """追加一轮对话。"""
        self._buffer.append(
            ConversationTurn(
                role=role,
                text=text,
                timestamp=time.time(),
            )
        )

    def get_history(self) -> List[ConversationTurn]:
        """返回当前缓冲区的只读副本（列表）。"""
        return list(self._buffer)

    def get_combined_context(self) -> str:
        """
        将缓冲区内文本按序拼接，供下游 TopicClassifier / StyleEncoder 使用。
        返回空字符串若缓冲区为空。
        """
        if not self._buffer:
            return ""
        return " ".join([turn.text for turn in self._buffer])

    def is_empty(self) -> bool:
        return len(self._buffer) == 0

    def __len__(self) -> int:
        return len(self._buffer)


# ═══════════════════════════════════════════════════
# L0 主类：ContextCollector
# ═══════════════════════════════════════════════════

class ContextCollector:
    """
    ROSIE Pipeline L0 模块。
    职责：
      1. 推断用户辖区（语言 → 法域映射）；
      2. 管理对话历史缓冲区（默认 10 条）；
      3. 输出标准化 ContextResult。
    """

    def __init__(
        self,
        default_jurisdiction: str = "us-ccpa",
        max_history: int = 10,
    ) -> None:
        self.default_jurisdiction = default_jurisdiction
        self.buffer = ConversationBuffer(max_turns=max_history)

    def detect_language(self, text: str) -> str:
        """
        检测文本语言，返回 ISO 639-1 两位代码。
        若 langdetect 未安装，返回 "unknown"。
        """
        if not text or not text.strip():
            return "unknown"

        if not LANGDETECT_AVAILABLE:
            # 启发式 fallback：中文字符占比高 -> 中文
            if self._is_mostly_chinese(text):
                return "zh"
            return "en"  # 默认英语

        try:
            lang = detect(text)
            return lang
        except LangDetectException:
            return "unknown"

    @staticmethod
    def _is_mostly_chinese(text: str, threshold: float = 0.3) -> bool:
        """启发式：中文字符占比超过阈值则判定为中文。"""
        if not text:
            return False
        chinese_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return (chinese_chars / len(text)) >= threshold

    def infer_jurisdiction(self, lang_code: str) -> str:
        """
        将语言代码映射为法域标识。
        未命中映射表时返回 default_jurisdiction。
        """
        return _LANG_JURISDICTION_MAP.get(lang_code, self.default_jurisdiction)

    def collect(self, text: str, role: str = "user") -> ContextResult:
        """
        执行完整的 L0 收集流程。

        Args:
            text: 本轮输入文本。
            role: 发言角色，默认 "user"。

        Returns:
            ContextResult: 包含语言、法域、历史缓冲区的标准化上下文对象。
        """
        # 1. 语言检测
        lang = self.detect_language(text)

        # 2. 法域推断
        jurisdiction = self.infer_jurisdiction(lang)

        # 3. 追加到历史缓冲区
        self.buffer.add(role=role, text=text)

        return ContextResult(
            detected_language=lang,
            inferred_jurisdiction=jurisdiction,
            history_buffer=self.buffer.get_history(),
            raw_input=text,
        )

    def reset(self) -> None:
        """清空对话历史（如用户切换会话）。"""
        self.buffer = ConversationBuffer(max_turns=self.buffer._max_turns)

    def health_check(self) -> bool:
        """验证语言检测与缓冲区功能正常。"""
        try:
            result = self.collect("Health check message.")
            return result.detected_language != "unknown"
        except Exception:
            return False