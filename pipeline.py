# engine/pipeline.py
"""
ROSIE Pipeline — 完整 L0-L7 架构
"""

import time
import json
from typing import Optional, List
from dataclasses import asdict

from engine import (
    PipelineResult, TopicResult, RiskAssessment,
    RiskLevel, ActionType, PIIEntity
)
from engine.ner import CombinedExplicitDetector
from engine.topic import TopicClassifier
from engine.assessor import ComplianceRuleEngine
from engine.stylometric import StyleEncoder
from engine.risk_assessor import UnifiedRiskScorer, LeakageRiskEstimator
from engine.suggestion_gen import RuleBasedSuggestionGenerator


# ========================
# L0: Context Collector
# ========================

class ContextCollector:
    """
    上下文收集器。
    推断用户辖区、收集对话历史。
    """

    # 语言 → 默认辖区映射
    LANG_JURISDICTION_MAP = {
        "en": "us-ccpa",
        "zh": "cn-pipl",
        "de": "eu-gdpr",
        "fr": "eu-gdpr",
        "es": "eu-gdpr",
        "it": "eu-gdpr",
        "pt": "br-lgpd",
        "ja": "jp-appi",
        "ko": "kr-pipa",
    }

    def __init__(self, default_jurisdiction: str = "eu-gdpr"):
        self.default_jurisdiction = default_jurisdiction
        self.conversation_buffer: List[str] = []
        self.max_buffer = 10

    def infer_jurisdiction(self, text: str, locale_hint: str = "") -> str:
        """
        从语言和 locale 推断辖区。
        优先使用用户手动设置，其次用 locale，最后用语言检测。
        """
        if locale_hint:
            return locale_hint

        try:
            from langdetect import detect
            lang = detect(text)
            jurisdiction = self.LANG_JURISDICTION_MAP.get(
                lang, self.default_jurisdiction
            )
            return jurisdiction
        except Exception:
            return self.default_jurisdiction

    def add_to_history(self, text: str):
        """添加到对话历史缓冲区"""
        self.conversation_buffer.append(text)
        if len(self.conversation_buffer) > self.max_buffer:
            self.conversation_buffer = self.conversation_buffer[
                -self.max_buffer:
            ]

    def get_history(self) -> List[str]:
        return list(self.conversation_buffer)

    def clear_history(self):
        self.conversation_buffer.clear()


# ========================
# L7: Audit Logger
# ========================

class AuditLogger:
    """
    本地审计日志。
    记录每次检测的决策过程，用于合规审计。
    """

    def __init__(self, log_path: str = "data/audit_log.jsonl"):
        self.log_path = log_path

    def log(self, result: PipelineResult):
        """追加一条审计记录"""
        import os
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "jurisdiction": result.jurisdiction,
            "risk_score": result.risk_score,
            "risk_level": result.risk_level,
            "num_entities": len(result.entities),
            "topic": result.topic.label if result.topic else None,
            "action": result.risk.action.value if result.risk else "pass",
            "latency_ms": result.latency_ms,
            "text_length": len(result.original_text),
            "text_hash": hash(result.original_text) % 10**8,
            # 不记录原始文本，保护隐私
        }

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ========================
# Pipeline Result 扩展
# ========================

# 在 engine/__init__.py 的 PipelineResult 基础上扩展
# 这里用一个新的 dataclass 包装

from dataclasses import dataclass, field


@dataclass
class FullPipelineResult:
    """完整的 pipeline 输出结果"""
    original_text: str
    entities: List[PIIEntity]
    topic: Optional[TopicResult]
    style_anomaly_score: float
    leakage_score: float
    risk: RiskAssessment
    risk_score: float
    risk_level: str
    risk_breakdown: dict
    suggestion: dict
    latency_ms: float
    jurisdiction: str


# ========================
# 主 Pipeline
# ========================

class RosiePipeline:
    """
    ROSIE 完整 Pipeline。
    L0 → L1 → L2 → L3 → L4 → L5 → L6(suggestion) → L7(audit)
    """

    def __init__(
        self,
        jurisdiction: str = "eu-gdpr",
        rules_dir: str = "shared/regulations/",
        enable_style: bool = True,
        enable_audit: bool = True,
    ):
        self.jurisdiction = jurisdiction
        self.enable_style = enable_style

        print("[ROSIE] Initializing pipeline...")

        # L0: Context Collector
        print("  [L0] Context Collector")
        self.context = ContextCollector(default_jurisdiction=jurisdiction)

        # L1: Explicit PII Detection
        print("  [L1] Explicit PII Detection (regex + NER)")
        self.explicit_detector = CombinedExplicitDetector()

        # L2: Semantic & Stylometric Analysis
        print("  [L2] Topic Classifier")
        self.topic_classifier = TopicClassifier()

        if enable_style:
            print("  [L2] Style Encoder")
            self.style_encoder = StyleEncoder()
        else:
            self.style_encoder = None

        # L3: Leakage Risk Estimator
        print("  [L3] Leakage Risk Estimator")
        self.leakage_estimator = LeakageRiskEstimator()

        # L4: Jurisdictional Policy Engine
        print("  [L4] Compliance Rule Engine")
        self.rule_engine = ComplianceRuleEngine(rules_dir="shared/regulations/")

        # L5: Unified Risk Scorer
        print("  [L5] Unified Risk Scorer")
        self.risk_scorer = UnifiedRiskScorer(jurisdiction=jurisdiction)

        # L6: Suggestion Generator
        print("  [L6] Suggestion Generator")
        self.suggestion_gen = RuleBasedSuggestionGenerator()

        # L7: Audit Logger
        if enable_audit:
            print("  [L7] Audit Logger")
            self.audit_logger = AuditLogger()
        else:
            self.audit_logger = None

        print(f"[ROSIE] Ready. Jurisdiction: {jurisdiction}")

    def process(
        self,
        text: str,
        jurisdiction: Optional[str] = None,
        conversation_history: Optional[List[str]] = None,
    ) -> FullPipelineResult:
        """
        处理一条 prompt，返回完整结果。
        """
        t_start = time.perf_counter()

        # L0: 上下文收集
        if jurisdiction is None:
            jurisdiction = self.context.infer_jurisdiction(text)
        self.context.add_to_history(text)
        history = conversation_history or self.context.get_history()

        # L1: 显式 PII 检测
        entities = self.explicit_detector.detect(text)

        # L2: 话题分类
        topic = self.topic_classifier.classify(text)

        # L2: 风格异常检测
        style_score = 0.0
        if self.style_encoder is not None:
            style_score = self.style_encoder.compute_anomaly_score(text)

        # L3: 泄露风险估计
        leakage_score = self.leakage_estimator.estimate(
            text, entities, history
        )

        # L4: 合规规则评估
        risk = self.rule_engine.evaluate(
            jurisdiction, entities, [topic]
        )

        # L5: 统一风险评分
        risk_result = self.risk_scorer.score(
            entities=entities,
            topic=topic,
            style_anomaly=style_score,
            risk_assessment=risk,
            text=text,
            conversation_history=history,
        )

        # L6: 生成改写建议
        suggestion = self.suggestion_gen.generate(
            text, entities, topic, risk
        )

        t_end = time.perf_counter()
        latency_ms = round((t_end - t_start) * 1000, 2)

        # 组装结果
        result = FullPipelineResult(
            original_text=text,
            entities=entities,
            topic=topic,
            style_anomaly_score=style_score,
            leakage_score=leakage_score,
            risk=risk,
            risk_score=risk_result["score"],
            risk_level=risk_result["level"],
            risk_breakdown=risk_result["breakdown"],
            suggestion=suggestion,
            latency_ms=latency_ms,
            jurisdiction=jurisdiction,
        )

        # L7: 审计日志
        if self.audit_logger:
            self.audit_logger.log(result)

        return result

    def set_jurisdiction(self, jurisdiction: str):
        self.jurisdiction = jurisdiction
        self.risk_scorer = UnifiedRiskScorer(jurisdiction=jurisdiction)
        print(f"[ROSIE] Jurisdiction set to {jurisdiction}")

    def reset_history(self):
        self.context.clear_history()


# ========================
# Pretty Print
# ========================

def print_result(result: FullPipelineResult):
    """打印结果，用于 CLI demo"""

    risk_colors = {"low": "\033[92m", "medium": "\033[93m", "high": "\033[91m"}
    reset = "\033[0m"

    print("\n" + "=" * 65)
    print(f"  ROSIE — Privacy Risk Analysis")
    print(f"  Jurisdiction: {result.jurisdiction}")
    print(f"  Latency: {result.latency_ms:.1f} ms")
    print("=" * 65)

    # 原始文本
    display_text = result.original_text
    if len(display_text) > 100:
        display_text = display_text[:100] + "..."
    print(f"\n  Input: {display_text}")

    # PII 实体
    print(f"\n  PII Entities ({len(result.entities)}):")
    if result.entities:
        for e in result.entities:
            print(
                f"    [{e.label.value:20s}] \"{e.text}\" "
                f"({e.source})"
            )
    else:
        print("    (none)")

    # 话题
    if result.topic:
        print(
            f"\n  Topic: {result.topic.label} "
            f"(confidence: {result.topic.confidence:.3f})"
        )

    # 子分数
    print(f"\n  Risk Breakdown:")
    bd = result.risk_breakdown
    print(f"    PII Score:      {bd.get('pii_score', 0):.4f}")
    print(f"    Semantic Score: {bd.get('semantic_score', 0):.4f}")
    print(f"    Leakage Score:  {bd.get('leakage_score', 0):.4f}")
    print(f"    Policy Score:   {bd.get('policy_score', 0):.4f}")

    # 全局风险
    level = result.risk_level
    color = risk_colors.get(level, "")
    print(
        f"\n  {color}Global Risk: {result.risk_score:.4f} "
        f"[{level.upper()}]{reset}"
    )
    print(f"  Action: {result.risk.action.value}")

    # 合规原因
    if result.risk.reasons:
        print(f"  Policy Reasons:")
        for reason in result.risk.reasons:
            print(f"    - {reason}")

    # 改写建议
    if result.suggestion and result.suggestion.get("changes"):
        print(f"\n  Suggestion:")
        print(f"    {result.suggestion['summary']}")
        print(f"    Modified: {result.suggestion['suggested_text'][:100]}...")

    print("=" * 65)


# ========================
# CLI 入口
# ========================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ROSIE Pipeline Demo")
    parser.add_argument(
        "--text", type=str, required=True, help="Input prompt"
    )
    parser.add_argument(
        "--jurisdiction", type=str, default=None,
        help="Jurisdiction (eu-gdpr, us-ccpa, cn-pipl, etc.)"
    )
    parser.add_argument(
        "--no-style", action="store_true",
        help="Disable style encoder"
    )
    args = parser.parse_args()

    pipeline = RosiePipeline(
        jurisdiction=args.jurisdiction or "eu-gdpr",
        enable_style=not args.no_style,
    )

    result = pipeline.process(
        args.text,
        jurisdiction=args.jurisdiction,
    )
    print_result(result)
