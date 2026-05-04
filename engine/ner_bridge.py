"""
engine/ner_bridge.py
重构后的 L1/L2 检测层。
主路径：ExplicitDetector（零延迟） -> NeuralNER（ONNX） -> Viterbi 约束 -> 合并去重。
spaCy 降级为可选后端精修。
"""

import re
from typing import List, Optional
from dataclasses import dataclass

# 复用现有类型
from engine import PIIEntity, PIIType

# 导入今日交付的 decoder
from engine.decoder import (
    BIOESViterbiDecoder,
    BIOES_LABEL2ID,
    BIOES_ID2LABEL,
    bioes_to_entities,
)


@dataclass
class DetectedEntity:
    """中间表示，便于合并去重。"""
    text: str
    pii_type: PIIType
    start: int
    end: int
    confidence: float
    source: str  # "regex" | "onnx" | "spacy_backend"


class ExplicitDetector:
    """
    基于正则/Trie 的显式 PII 检测（零延迟路径）。
    完全替代你现有的 regex 逻辑，可独立在 Extension 中复用（JS 移植）。
    """
    
    PATTERNS = {
        PIIType.email: re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
        PIIType.phone: re.compile(r"(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"),
        PIIType.ssn: re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"),
        PIIType.credit_card: re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        PIIType.ip_address: re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    }

    def detect(self, text: str) -> List[DetectedEntity]:
        results = []
        for pii_type, pattern in self.PATTERNS.items():
            for m in pattern.finditer(text):
                results.append(DetectedEntity(
                    text=m.group(),
                    pii_type=pii_type,
                    start=m.start(),
                    end=m.end(),
                    confidence=1.0,
                    source="regex",
                ))
        return results


class NeuralNER:
    """
    轻量 ONNX NER（主路径）。
    今日先给框架，明日你接入真实 ONNX 模型后替换 predict() 实现。
    """
    
    # BIOES 实体类型 -> PIIType 映射
    TYPE_MAP = {
        "PER": PIIType.person,
        "LOC": PIIType.address,      # 如需细分 LOC/ADDRESS，可扩展
        "ORG": PIIType.other,        # 建议你在 __init__.py 新增 organization
    }

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.decoder = BIOESViterbiDecoder(BIOES_LABEL2ID, BIOES_ID2LABEL)
        self._session = None
        if model_path:
            self._load_model(model_path)
    
    def _load_model(self, path: str):
        import onnxruntime as ort
        self._session = ort.InferenceSession(path)
        self.input_name = self._session.get_inputs()[0].name

    def predict(self, text: str) -> List[DetectedEntity]:
        """
        今日 MOCK 实现：返回空列表。
        明日你接入 ONNX 后：
          1. Tokenize text -> tokens
          2. ONNX 推理 -> emissions (seq_len, n_tags)
          3. self.decoder.decode(emissions) -> bioes_tags
          4. bioes_to_entities() -> 合并为 DetectedEntity
        """
        if self._session is None:
            return []
        
        # TODO: 接入真实 ONNX 推理
        # tokens = tokenizer.tokenize(text)
        # emissions = self._session.run(None, {self.input_name: inputs})[0]
        # bioes_tags = self.decoder.decode(emissions[0])
        # entities = bioes_to_entities(tokens, bioes_tags)
        # ... 映射为 DetectedEntity
        return []


class CombinedDetector:
    """
    合并检测器：规则优先，模型补充，去重合并。
    替代你现有的 CombinedExplicitDetector / SpacyNERDetector。
    """
    
    def __init__(self, onnx_model_path: Optional[str] = None):
        self.explicit = ExplicitDetector()
        self.neural = NeuralNER(onnx_model_path)
    
    def detect(self, text: str) -> List[PIIEntity]:
        # 1. 规则检测（零延迟）
        rule_results = self.explicit.detect(text)
        
        # 2. 神经检测（sentence 级触发时调用）
        neural_results = self.neural.predict(text)
        
        # 3. 合并去重（优先保留规则结果，因其置信度 1.0）
        all_results = { (r.start, r.end): r for r in rule_results }
        for r in neural_results:
            key = (r.start, r.end)
            if key not in all_results:
                all_results[key] = r
        
        # 4. 转换为现有 PIIEntity 格式（兼容 L3/L4/L5）
        return [
            PIIEntity(
                text=e.text,
                type=e.pii_type,
                start=e.start,
                end=e.end,
                confidence=e.confidence,
                source=e.source,
            )
            for e in sorted(all_results.values(), key=lambda x: x.start)
        ]