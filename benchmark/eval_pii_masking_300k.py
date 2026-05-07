"""
benchmark/eval_pii_masking_300k.py
在 PII-Masking-300k 上评估 token-level / span-level F1。
"""

from datasets import load_dataset
from seqeval.metrics import classification_report
from pipeline import RosiePipeline

LABEL_MAP = {
    "first_name": "PER", "last_name": "PER",
    "email": "O", "phone": "O",
    "street_address": "LOC", "city": "LOC", "country": "LOC",
    "ssn": "O", "credit_card": "O",
}


def convert_to_bioes(text: str, spans: list) -> list:
    tokens = text.split()
    labels = ["O"] * len(tokens)
    # TODO: 字符偏移到 token 索引映射，分配 B-/I-/E-/S-
    return labels


def main():
    ds = load_dataset("ai4privacy/pii-masking-300k", split="test")
    pipeline = RosiePipeline()
    y_true, y_pred = [], []
    for sample in ds.select(range(1000)):
        text = sample["text"]
        gold_labels = convert_to_bioes(text, sample["privacy_mask"])
        result = pipeline.process_sentence(text, context=[], jurisdiction="us-ccpa")
        pred_labels = ["O"] * len(text.split())  # TODO: 从 result.entities 还原 BIOES
        y_true.append(gold_labels)
        y_pred.append(pred_labels)
    print(classification_report(y_true, y_pred))


if __name__ == "__main__":
    main()