# engine/suggestion_gen.py
"""
改写建议生成器。
P0 阶段：基于规则的占位符替换。
P2 阶段：接入 phi-3-mini 生成自然语言改写。
"""

import re
from typing import List, Optional

from engine import PIIEntity, PIIType, TopicResult, RiskAssessment, RiskLevel


# 占位符映射
PLACEHOLDER_MAP = {
    PIIType.PERSON: "[PERSON]",
    PIIType.EMAIL: "[EMAIL]",
    PIIType.PHONE: "[PHONE]",
    PIIType.SSN: "[SSN]",
    PIIType.CREDIT_CARD: "[CREDIT_CARD]",
    PIIType.ADDRESS: "[ADDRESS]",
    PIIType.DATE_OF_BIRTH: "[DATE_OF_BIRTH]",
    PIIType.IP_ADDRESS: "[IP_ADDRESS]",
    PIIType.PASSPORT: "[PASSPORT]",
    PIIType.HEALTH_CONDITION: "[HEALTH_CONDITION]",
    PIIType.OTHER: "[REDACTED]",
}


class RuleBasedSuggestionGenerator:
    """
    基于规则的改写建议生成器。
    用占位符替换敏感实体，保留句子结构。
    """

    def __init__(self):
        self.placeholder_map = PLACEHOLDER_MAP

    def generate(
        self,
        text: str,
        entities: List[PIIEntity],
        topic: Optional[TopicResult] = None,
        risk: Optional[RiskAssessment] = None,
    ) -> dict:
        """
        生成改写建议。
        返回 {
            "suggested_text": str,   # 改写后的文本
            "summary": str,          # 给用户的简要说明
            "changes": list,         # 具体改动列表
        }
        """
        if not entities:
            return {
                "suggested_text": text,
                "summary": "No sensitive information detected.",
                "changes": [],
            }

        # 按 start 降序排列，从后往前替换避免 offset 错乱
        sorted_entities = sorted(
            entities, key=lambda e: e.start, reverse=True
        )

        modified_text = text
        changes = []

        for entity in sorted_entities:
            placeholder = self.placeholder_map.get(
                entity.label, "[REDACTED]"
            )
            old_text = modified_text[entity.start:entity.end]
            modified_text = (
                modified_text[:entity.start]
                + placeholder
                + modified_text[entity.end:]
            )
            changes.append({
                "original": old_text,
                "replacement": placeholder,
                "label": entity.label.value,
                "position": f"{entity.start}-{entity.end}",
            })

        # 生成摘要
        summary = self._build_summary(entities, topic, risk)

        return {
            "suggested_text": modified_text,
            "summary": summary,
            "changes": changes,
        }

    def _build_summary(
        self,
        entities: List[PIIEntity],
        topic: Optional[TopicResult],
        risk: Optional[RiskAssessment],
    ) -> str:
        """生成人类可读的风险摘要"""
        parts = []

        # PII 摘要
        pii_counts = {}
        for e in entities:
            label = e.label.value
            pii_counts[label] = pii_counts.get(label, 0) + 1

        pii_items = [
            f"{count} {label}(s)"
            for label, count in sorted(pii_counts.items())
        ]
        parts.append(
            f"Detected {len(entities)} sensitive items: "
            + ", ".join(pii_items)
        )

        # 话题摘要
        if topic and topic.label != "general":
            parts.append(
                f"Sensitive topic: {topic.label} "
                f"(confidence: {topic.confidence:.0%})"
            )

        # 风险摘要
        if risk:
            action_messages = {
                "pass": "This prompt appears safe to send.",
                "auto_redact": "Sensitive items have been auto-redacted.",
                "warn_user": "Please review the highlighted items before sending.",
                "require_consent": "This prompt contains regulated data. "
                                   "Confirmation required.",
                "block": "This prompt is blocked due to high-risk content.",
            }
            msg = action_messages.get(
                risk.action.value,
                f"Action: {risk.action.value}",
            )
            parts.append(msg)

        return " | ".join(parts)


class LLMSuggestionGenerator:
    """
    基于 phi-3-mini 的改写建议生成器。
    P2 阶段实现，替代 RuleBasedSuggestionGenerator。
    """

    def __init__(self, llm_backend=None):
        self.llm = llm_backend

    def generate(
        self,
        text: str,
        entities: List[PIIEntity],
        topic: Optional[TopicResult] = None,
        risk: Optional[RiskAssessment] = None,
    ) -> dict:
        """
        用 LLM 生成自然语言改写建议。
        如果 llm_backend 不可用，回退到规则方法。
        """
        if self.llm is None:
            # 回退
            fallback = RuleBasedSuggestionGenerator()
            return fallback.generate(text, entities, topic, risk)

        entity_str = ", ".join(
            [f"{e.label.value}:{e.text}" for e in entities]
        )

        prompt = (
            f"Rewrite the following text to remove sensitive information "
            f"while preserving the core question and meaning.\n\n"
            f"Sensitive items to anonymize: {entity_str}\n\n"
            f"Original: {text}\n\n"
            f"Anonymized:"
        )

        try:
            result = self.llm.generate(prompt, max_tokens=200)
            suggested_text = result.strip()
        except Exception:
            fallback = RuleBasedSuggestionGenerator()
            return fallback.generate(text, entities, topic, risk)

        summary = (
            f"AI-generated anonymized version. "
            f"Removed {len(entities)} sensitive items."
        )

        changes = [
            {
                "original": e.text,
                "replacement": f"[{e.label.value.upper()}]",
                "label": e.label.value,
                "position": f"{e.start}-{e.end}",
            }
            for e in entities
        ]

        return {
            "suggested_text": suggested_text,
            "summary": summary,
            "changes": changes,
        }
