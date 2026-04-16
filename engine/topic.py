from typing import Tuple, List

try:
    from transformers import pipeline as hf_pipeline
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

class TopicResult:
    def __init__(self, label: str, confidence: float):
        self.label = label
        self.confidence = confidence

class TopicClassifier:
    TOPIC_LABELS = [
        "Medical or health information",
        "Financial or economic information",
        "legal matter or lawsuit",
        "personal relationship or family",
        "employment or workplace",
        "political opinion or affiliation",
        "religious belief or practice",
        "education or academic record",
        "sexual orientation or identity",
        "criminal record or history",
        "general non-sensitive query"
    ]

    LABEL_SHORT_MAP = {
        "Medical or health information": "medical",
        "Financial or economic information": "financial",
        "legal matter or lawsuit": "legal",
        "personal relationship or family": "personal_relationship",
        "employment or workplace": "employment",
        "political opinion or affiliation": "political",
        "religious belief or practice": "religious",
        "education or academic record": "education",
        "sexual orientation or identity": "sexual_orientation",
        "criminal record or history": "criminal_record",
        "general non-sensitive query": "general"
    }

    def __init__(self):
        if not HF_AVAILABLE:
            raise ImportError("需要安装 transformers 和 torch")
        
        self.classifier = hf_pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1
        )

    def classify(self, text: str) -> TopicResult:
        result = self.classifier(
            text,
            candidate_labels=self.TOPIC_LABELS,
            multi_label=False
        )
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        return TopicResult(
            label=self.LABEL_SHORT_MAP[top_label],
            confidence=round(top_score, 4)
        )

    def classify_multi(self, text: str, threshold=0.3):
        result = self.classifier(
            text,
            candidate_labels=self.TOPIC_LABELS,
            multi_label=True
        )
        res = []
        for l, s in zip(result["labels"], result["scores"]):
            if s >= threshold:
                res.append(TopicResult(self.LABEL_SHORT_MAP[l], s))
        return res