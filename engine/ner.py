from typing import List, Optional
from engine import PIIEntity, PIIType
import spacy

SPACY_LABEL_MAP = {
    'PERSON': PIIType.PERSON,
    'ORG': PIIType.OTHER,
    'LOC': PIIType.ADDRESS,
    'FAC': PIIType.ADDRESS,
    'GPE': PIIType.ADDRESS,
    'DATE':None,
    'CARDINAL': PIIType.OTHER,
    'MONEY': PIIType.OTHER,
    'EMAIL': PIIType.EMAIL,
    'PHONE': PIIType.PHONE
}

_DEFAULT_NER_CONFIDENCE = 0.85

class SpacyNERDetector:
    def __init__(self, model_name: str = 'en_core_web_sm') -> None:
        self.nlp = spacy.load(model_name)

    def detect(self, text: str) -> List[PIIEntity]:
        doc = self.nlp(text)
        return [
            PIIEntity(
                text=ent.text,
                label=SPACY_LABEL_MAP[ent.label_],
                start=ent.start_char,
                end=ent.end_char,
                confidence=_DEFAULT_NER_CONFIDENCE,
                source=f"ner:spacy:{ent.label_}"
            )
            for ent in doc.ents
            if ent.label_ in SPACY_LABEL_MAP and SPACY_LABEL_MAP.get(ent.label_) is not None
        ]

# ====================== 修复：移到顶层 ======================
class CombinedExplicitDetector:
    def __init__(self) -> None:
        from engine.rule_based import RuleBasedDetector
        
        self.regex_detector = RuleBasedDetector()  # 你原来打错成 reged
        self.ner_detector = SpacyNERDetector()

    def detect(self, text: str) -> List[PIIEntity]:
        return self._deduplicate([
            *self.regex_detector.detect(text),
            *self.ner_detector.detect(text)
        ])

    @staticmethod
    def _deduplicate(entities: List[PIIEntity]) -> List[PIIEntity]:
        if not entities:
            return []
        
        entities.sort(key=lambda e: e.confidence, reverse=True)
        kept: List[PIIEntity] = []

        for ent in entities:
            if not any(ent.start < ex.end and ent.end > ex.start for ex in kept):
                kept.append(ent)

        return sorted(kept, key=lambda e: e.start)