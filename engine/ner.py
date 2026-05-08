"""
engine/ner.py
L1 显式 PII 检测器（SpaCy NER + 规则正则）。
扁平结构，零子目录，直接覆盖原文件使用。
"""

from __future__ import annotations
import re
import time
from typing import List, Dict, Any, Tuple

# 核心类型导入（要求 engine/__init__.py 已定义 PIIEntity / PIIType）
from engine import PIIEntity, PIIType
from engine.base import BaseDetector, register_detector

# spaCy 为可选依赖；若未安装，SpacyNERDetector 退化为空列表返回，不阻塞 Pipeline
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    spacy = None  # type: ignore
    SPACY_AVAILABLE = False


# ═══════════════════════════════════════════════════
# 兼容层：自适应 PIIType 成员命名（大写/小写/混合）
# ═══════════════════════════════════════════════════

def _p(name: str) -> PIIType:
    """
    将字符串名（如 'person'）解析为 PIIType 成员。
    兼容全大写、全小写、原始大小写三种定义风格。
    """
    candidates = [name, name.upper(), name.lower(), name.title()]
    for c in candidates:
        if hasattr(PIIType, c):
            return getattr(PIIType, c)
    # 兜底：尝试成员值匹配（如 PIIType.PERSON = "person"）
    for member in PIIType:
        if member.value == name.lower():
            return member
    return PIIType.OTHER if hasattr(PIIType, "OTHER") else list(PIIType)[-1]


# ═══════════════════════════════════════════════════
# 底层检测器 A：SpaCy NER
# ═══════════════════════════════════════════════════

class SpacyNERDetector:
    """
    基于 spaCy 的命名实体识别器。
    将 spaCy 原生标签映射到项目标准 PIIType。
    """

    # spaCy 原生标签 -> 字符串名（由 _p() 解析为实际 PIIType）
    _LABEL_MAP: Dict[str, str] = {
        "PERSON": "person",
        "PER": "person",
        "GPE": "address",      # 地缘政治实体（国家、城市）
        "LOC": "address",      # 自然地理位置
        "FAC": "address",      # 设施、建筑
        "ORG": "other",        # 组织通常不直接视为 PII
        "EMAIL": "email",
        "PHONE": "phone",
        "DATE": "date_of_birth",
    }

    def __init__(self, model: str = "en_core_web_sm") -> None:
        self.model_name = model
        self.nlp: Any = None

        if not SPACY_AVAILABLE:
            print("[SpacyNERDetector] spaCy not installed. Detector disabled.")
            return

        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(
                f"[SpacyNERDetector] Model '{model}' not found. "
                f"Run: python -m spacy download {model}"
            )

    def detect(self, text: str) -> List[PIIEntity]:
        """
        执行 spaCy NER 检测。

        Args:
            text: 原始输入文本。

        Returns:
            List[PIIEntity]: 检测到的实体列表；模型不可用时返回空列表。
        """
        if not self.nlp or not text:
            return []

        doc = self.nlp(text)
        entities: List[PIIEntity] = []

        for ent in doc.ents:
            type_key = self._LABEL_MAP.get(ent.label_)
            if type_key is None:
                continue  # 忽略未映射标签

            entities.append(
                PIIEntity(
                    text=ent.text,
                    type=_p(type_key),
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=0.85,
                    source="spacy_ner",
                )
            )

        return entities


# ═══════════════════════════════════════════════════
# 底层检测器 B：显式规则正则
# ═══════════════════════════════════════════════════

class CombinedExplicitDetector:
    """
    基于硬编码正则的高置信度显式 PII 检测器。
    覆盖邮箱、电话、SSN、信用卡、IP、护照等强模式实体。
    """

    # 预编译正则：(compiled_pattern, type_key, confidence)
    _PATTERNS: List[Tuple[re.Pattern[str], str, float]] = [
        (
            re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
            "email",
            0.98,
        ),
        (
            re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'),
            "phone",
            0.95,
        ),
        (
            re.compile(r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b'),
            "ssn",
            0.95,
        ),
        (
            re.compile(r'\b(?:\d{4}[-.\s]?){3}\d{4}\b'),
            "credit_card",
            0.90,
        ),
        (
            re.compile(r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\b'),
            "ip_address",
            0.95,
        ),
        (
            re.compile(r'\b[A-Z]\d{8}\b'),
            "passport",
            0.80,
        ),
        (
            re.compile(r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b'),
            "date_of_birth",
            0.70,
        ),
    ]

    def __init__(self) -> None:
        pass

    def detect(self, text: str) -> List[PIIEntity]:
        if not text:
            return []

        entities: List[PIIEntity] = []
        seen_spans: set[Tuple[int, int]] = set()

        for pattern, type_key, confidence in self._PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.start(), match.end()

                if (start, end) in seen_spans:
                    continue
                seen_spans.add((start, end))

                entities.append(
                    PIIEntity(
                        text=text[start:end],
                        type=_p(type_key),
                        start=start,
                        end=end,
                        confidence=confidence,
                        source="explicit_regex",
                    )
                )

        return entities


# ═══════════════════════════════════════════════════
# 统一封装：SpacyDetector（符合 BaseDetector 接口）
# ═══════════════════════════════════════════════════

class SpacyDetector(BaseDetector):
    """
    旧版 SpaCy + 规则检测器的统一接口封装。
    内部复用 SpacyNERDetector 与 CombinedExplicitDetector，
    对外暴露单一 detect() 入口，并自动注册到全局注册表。
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        merge_strategy: str = "union",
        confidence_threshold: float = 0.75,
    ) -> None:
        self._name = "spacy"
        self._merge_strategy = merge_strategy
        self._threshold = confidence_threshold

        self._spacy_engine = SpacyNERDetector(model=spacy_model)
        self._explicit_engine = CombinedExplicitDetector()

        self._latency_samples: List[float] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def latency_profile(self) -> Dict[str, Any]:
        avg_ms = (
            sum(self._latency_samples) / len(self._latency_samples) * 1000
            if self._latency_samples
            else 0.0
        )
        return {
            "avg_ms": round(avg_ms, 3),
            "p95_ms": round(avg_ms, 3),
            "backend": "spacy+regex",
            "batch_capable": False,
        }

    def detect(self, text: str) -> List[PIIEntity]:
        if not text or not text.strip():
            return []

        t0 = time.perf_counter()

        spacy_raw = self._safe_call(self._spacy_engine, text)
        explicit_raw = self._safe_call(self._explicit_engine, text)

        merged = self._merge(spacy_raw, explicit_raw)
        result = [e for e in merged if e.confidence >= self._threshold]

        self._latency_samples.append(time.perf_counter() - t0)
        if len(self._latency_samples) > 100:
            self._latency_samples.pop(0)

        return result

    def warmup(self) -> None:
        self.detect("Rosie warmup text for spacy detector.")

    def health_check(self) -> bool:
        try:
            self.detect("Health check email@example.com 123-45-6789.")
            return True
        except Exception:
            return False

    def _safe_call(self, detector, text: str) -> List[PIIEntity]:
        try:
            raw = detector.detect(text)
        except Exception as exc:
            print(f"[{self._name}] Sub-detector {type(detector).__name__} failed: {exc}")
            return []

        if raw and isinstance(raw[0], PIIEntity):
            return raw

        entities: List[PIIEntity] = []
        for item in raw:
            if isinstance(item, dict):
                entities.append(
                    PIIEntity(
                        text=item.get("text", ""),
                        type=_p(item.get("type", "other")),
                        start=item.get("start", 0),
                        end=item.get("end", 0),
                        confidence=item.get("confidence", 1.0),
                        source=item.get("source", type(detector).__name__),
                    )
                )
        return entities

    def _merge(self, a: List[PIIEntity], b: List[PIIEntity]) -> List[PIIEntity]:
        seen: Dict[Tuple[int, int, Any], PIIEntity] = {}
        for e in a + b:
            key = (e.start, e.end, e.type)
            if key not in seen:
                seen[key] = e
        return list(seen.values())


register_detector("spacy", SpacyDetector)