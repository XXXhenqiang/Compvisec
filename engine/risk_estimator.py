# engine/risk_assessor.py
"""
L5 统一风险评分 + L3 泄露风险估计器
"""

from typing import List, Optional
from collections import Counter

from engine import (
    PIIEntity, TopicResult, RiskAssessment,
    RiskLevel, ActionType, PIIType
)


# ========================
# L3: 泄露风险估计器
# ========================

class LeakageRiskEstimator:
    """
    泄露风险估计器。
    三个子分数全部用规则/统计方法，无 LLM。
    """

    # PII 类型的敏感权重
    SENSITIVITY_WEIGHTS = {
        PIIType.SSN: 1.0,
        PIIType.CREDIT_CARD: 1.0,
        PIIType.HEALTH_CONDITION: 0.9,
        PIIType.PERSON: 0.7,
        PIIType.EMAIL: 0.5,
        PIIType.PHONE: 0.6,
        PIIType.ADDRESS: 0.8,
        PIIType.DATE_OF_BIRTH: 0.7,
        PIIType.IP_ADDRESS: 0.4,
        PIIType.PASSPORT: 0.9,
        PIIType.OTHER: 0.2,
    }

    # 信息具体程度关键词
    HIGH_SPECIFICITY_MARKERS = [
        "diagnosed with", "prescribed", "my doctor",
        "my address is", "my SSN", "my card number",
        "born on", "date of birth", "my phone number",
        "I live at", "registered at", "my email is",
    ]

    LOW_SPECIFICITY_MARKERS = [
        "someone I know", "a friend of mine",
        "I read that", "generally speaking",
        "hypothetically", "in theory",
        "what if", "asking for a friend",
    ]

    def __init__(self, max_pii_types: int = 10):
        self.max_pii_types = max_pii_types
        self.conversation_history: List[dict] = []

    def estimate(
        self,
        text: str,
        entities: List[PIIEntity],
        conversation_history: Optional[List[str]] = None,
    ) -> float:
        """
        综合泄露风险分数 ∈ [0, 1]
        """
        # 子分数 1：多轮累积风险
        cumulative = self._cumulative_risk(
            entities, conversation_history
        )

        # 子分数 2：信息具体程度
        specificity = self._specificity_score(text, entities)

        # 子分数 3：实体密度
        density = self._density_score(text, entities)

        # 加权融合
        leakage_score = (
            0.4 * cumulative + 0.3 * specificity + 0.3 * density
        )
        return round(min(1.0, max(0.0, leakage_score)), 4)

    def _cumulative_risk(
        self,
        entities: List[PIIEntity],
        conversation_history: Optional[List[str]],
    ) -> float:
        """
        多轮对话中累积暴露的 PII 类型越多，风险越高。
        """
        current_types = set(e.label for e in entities)

        # 如果有历史，统计历史中暴露的类型
        if conversation_history:
            # 简单统计：历史轮次中的实体类型
            # 实际部署中应保存历史实体
            historical_types = set()
            for hist_text in conversation_history:
                # 这里简化：只看当前轮的实体
                pass
            all_types = current_types | historical_types
        else:
            all_types = current_types

        if self.max_pii_types == 0:
            return 0.0
        return len(all_types) / self.max_pii_types

    def _specificity_score(
        self, text: str, entities: List[PIIEntity]
    ) -> float:
        """
        信息越具体（带上下文描述），泄露风险越高。
        """
        if not entities:
            return 0.0

        text_lower = text.lower()

        high_count = sum(
            1 for marker in self.HIGH_SPECIFICITY_MARKERS
            if marker.lower() in text_lower
        )
        low_count = sum(
            1 for marker in self.LOW_SPECIFICITY_MARKERS
            if marker.lower() in text_lower
        )

        # 基础分：实体置信度平均值
        base_score = (
            sum(e.confidence for e in entities) / len(entities)
        )

        # 调整：高具体性关键词加分，低具体性减分
        adjustment = high_count * 0.05 - low_count * 0.1

        return min(1.0, max(0.0, base_score + adjustment))

    def _density_score(
        self, text: str, entities: List[PIIEntity]
    ) -> float:
        """
        PII token 占总 token 的比例越高，泄露风险越高。
        """
        if not text or not entities:
            return 0.0

        pii_chars = sum(len(e.text) for e in entities)
        total_chars = len(text)

        if total_chars == 0:
            return 0.0

        density = pii_chars / total_chars
        # 归一化：密度 0.3 以上就算高风险
        return min(1.0, density / 0.3)


# ========================
# L5: 统一风险评分
# ========================

# 辖区权重配置
JURISDICTION_WEIGHTS = {
    # GDPR 更重视合规和语义风险
    "eu-gdpr": {"pii": 0.25, "semantic": 0.20, "leakage": 0.25, "policy": 0.30},
    # CCPA 更重视 PII
    "us-ccpa": {"pii": 0.35, "semantic": 0.15, "leakage": 0.20, "policy": 0.30},
    # PIPL 平衡
    "cn-pipl": {"pii": 0.30, "semantic": 0.20, "leakage": 0.20, "policy": 0.30},
    # 默认
    "default": {"pii": 0.30, "semantic": 0.20, "leakage": 0.25, "policy": 0.25},
}


class UnifiedRiskScorer:
    """
    L5 统一风险评分。
    融合 L1 (PII) + L2 (语义/风格) + L3 (泄露) + L4 (合规) 四个子分数。
    """

    def __init__(self, jurisdiction: str = "eu-gdpr"):
        self.jurisdiction = jurisdiction
        self.leakage_estimator = LeakageRiskEstimator()
        self.weights = JURISDICTION_WEIGHTS.get(
            jurisdiction, JURISDICTION_WEIGHTS["default"]
        )

    def score(
        self,
        entities: List[PIIEntity],
        topic: Optional[TopicResult],
        style_anomaly: float,
        risk_assessment: RiskAssessment,
        text: str = "",
        conversation_history: Optional[List[str]] = None,
    ) -> dict:
        """
        计算统一风险分数。
        返回 {"score": float, "level": str, "breakdown": dict}
        """

        # L1 分数：基于 PII 敏感度
        pii_score = self._compute_pii_score(entities)

        # L2 分数：话题 + 风格
        semantic_score = self._compute_semantic_score(
            topic, style_anomaly
        )

        # L3 分数：泄露风险
        leakage_score = self.leakage_estimator.estimate(
            text, entities, conversation_history
        )

        # L4 分数：合规风险
        policy_score = self._compute_policy_score(risk_assessment)

        # 加权融合
        global_score = (
            self.weights["pii"] * pii_score
            + self.weights["semantic"] * semantic_score
            + self.weights["leakage"] * leakage_score
            + self.weights["policy"] * policy_score
        )
        global_score = round(min(1.0, max(0.0, global_score)), 4)

        # 映射到风险等级
        if global_score < 0.3:
            level = "low"
        elif global_score < 0.6:
            level = "medium"
        else:
            level = "high"

        return {
            "score": global_score,
            "level": level,
            "breakdown": {
                "pii_score": round(pii_score, 4),
                "semantic_score": round(semantic_score, 4),
                "leakage_score": round(leakage_score, 4),
                "policy_score": round(policy_score, 4),
            },
            "weights": self.weights,
        }

    def _compute_pii_score(
        self, entities: List[PIIEntity]
    ) -> float:
        """基于 PII 类型的敏感权重计算"""
        if not entities:
            return 0.0

        max_weight = max(
            LeakageRiskEstimator.SENSITIVITY_WEIGHTS.get(
                e.label, 0.2
            )
            for e in entities
        )
        # 实体数量越多，分数越高（对数增长）
        import math
        count_factor = min(1.0, math.log2(len(entities) + 1) / 4)

        return min(1.0, max_weight * 0.6 + count_factor * 0.4)

    def _compute_semantic_score(
        self,
        topic: Optional[TopicResult],
        style_anomaly: float,
    ) -> float:
        """话题敏感度 + 风格异常度"""
        topic_score = 0.0
        if topic:
            sensitive_topics = {
                "medical": 0.9,
                "financial": 0.7,
                "legal": 0.6,
                "political": 0.8,
                "religious": 0.7,
                "sexual_orientation": 0.9,
                "personal_relationship": 0.5,
                "employment": 0.4,
                "education": 0.3,
                "general": 0.0,
            }
            topic_score = sensitive_topics.get(topic.label, 0.3)
            topic_score *= topic.confidence

        return min(1.0, topic_score * 0.6 + style_anomaly * 0.4)

    def _compute_policy_score(
        self, risk_assessment: RiskAssessment
    ) -> float:
        """基于合规评估的风险等级"""
        level_map = {
            RiskLevel.LOW: 0.2,
            RiskLevel.MEDIUM: 0.5,
            RiskLevel.HIGH: 0.9,
        }
        return level_map.get(risk_assessment.risk_level, 0.2)
