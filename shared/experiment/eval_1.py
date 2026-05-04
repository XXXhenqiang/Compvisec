# experiments/eval_detection.py
"""
实验 1：显式 PII 检测性能评估
对比系统：Rule-Only / NER-Only / Combined (Ours)
指标：Precision, Recall, F1, FNR
数据：data/pii_test.jsonl (合成) + data/enron_subset.jsonl (假阳性)
"""

import json
import os
import time
import sys
from typing import List, Dict, Tuple, Set
from collections import defaultdict, Counter
from dataclasses import dataclass

# 确保能导入 engine 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath((__file__))))))


# ========================
# 标签映射
# ========================

# 合成数据集标签 → 统一标签（大写）
LABEL_NORMALIZE = {
    "FULLNAME": "FULLNAME",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "SSN": "SSN",
    "CREDIT_CARD": "CREDIT_CARD",
    "HEALTH_CONDITION": "HEALTH_CONDITION",
    "MEDICATION": "MEDICATION",
    "ADDRESS": "ADDRESS",
    "DATE_OF_BIRTH": "DATE_OF_BIRTH",
    "IP_ADDRESS": "IP_ADDRESS",
    "URL": "URL",
    "COMPANY": "COMPANY",
}

# 检测器输出标签 → 统一标签
DETECTOR_LABEL_MAP = {
    # rule_based.py 输出 (PIIType.value)
    "email": "EMAIL",
    "phone": "PHONE",
    "ssn": "SSN",
    "credit_card": "CREDIT_CARD",
    "person": "FULLNAME",
    "address": "ADDRESS",
    "date_of_birth": "DATE_OF_BIRTH",
    "ip_address": "IP_ADDRESS",
    "health_condition": "HEALTH_CONDITION",
    "passport": "PASSPORT",
    "other": "OTHER",

    # spaCy NER 输出
    "PERSON": "FULLNAME",
    "GPE": "ADDRESS",
    "LOC": "ADDRESS",
    "FAC": "ADDRESS",
    "ORG": "COMPANY",
    "DATE": "DATE",
}


def normalize_detector_label(raw: str) -> str:
    """将检测器输出的标签统一"""
    # 去掉 source 前缀
    if ":" in raw:
        raw = raw.split(":")[-1]
    return DETECTOR_LABEL_MAP.get(raw, raw.upper())


# ========================
# 数据加载
# ========================

def load_dataset(path: str) -> List[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


# ========================
# Span 匹配评估
# ========================

@dataclass
class Span:
    label: str
    start: int
    end: int
    text: str = ""


def entities_to_spans(entities: List[dict]) -> List[Span]:
    """将实体列表转为 Span 对象"""
    spans = []
    for ent in entities:
        label = LABEL_NORMALIZE.get(ent["label"].upper(), ent["label"].upper())
        spans.append(Span(
            label=label,
            start=ent["start"],
            end=ent["end"],
            text=ent.get("text", ""),
        ))
    return spans


def detector_results_to_spans(results) -> List[Span]:
    """将检测器输出转为 Span 对象"""
    spans = []
    for r in results:
        # 兼容不同检测器的输出格式
        if hasattr(r, 'label'):
            # PIIEntity 对象
            label = normalize_detector_label(r.label.value if hasattr(r.label, 'value') else str(r.label))
            spans.append(Span(
                label=label,
                start=r.start,
                end=r.end,
                text=r.text,
            ))
        elif isinstance(r, dict):
            label = normalize_detector_label(r.get("label", ""))
            spans.append(Span(
                label=label,
                start=r.get("start", 0),
                end=r.get("end", 0),
                text=r.get("text", ""),
            ))
    return spans


def spans_overlap(span1: Span, span2: Span) -> bool:
    """判断两个 span 是否有重叠"""
    return not (span1.end <= span2.start or span1.start >= span2.end)


def evaluate_spans(
    pred_spans: List[Span],
    gt_spans: List[Span],
    match_type: str = "overlap",  # "overlap" 或 "exact"
) -> Dict:
    """
    计算 span 级别的 TP, FP, FN。
    match_type="overlap": span 重叠且标签匹配算 TP
    match_type="exact": span 完全相同算 TP
    """
    matched_pred = set()
    matched_gt = set()
    tp = 0

    for gi, gt in enumerate(gt_spans):
        for pi, pred in enumerate(pred_spans):
            if pi in matched_pred:
                continue

            if match_type == "overlap":
                is_match = spans_overlap(gt, pred) and gt.label == pred.label
            else:  # exact
                is_match = (gt.start == pred.start and
                           gt.end == pred.end and
                           gt.label == pred.label)

            if is_match:
                tp += 1
                matched_gt.add(gi)
                matched_pred.add(pi)
                break

    fp = len(pred_spans) - len(matched_pred)
    fn = len(gt_spans) - len(matched_gt)

    return {"tp": tp, "fp": fp, "fn": fn}


def compute_metrics(tp: int, fp: int, fn: int) -> Dict:
    """计算 Precision, Recall, F1, FNR"""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fnr": round(fnr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ========================
# 检测器封装
# ========================

class DetectorWrapper:
    """统一检测器接口"""

    def __init__(self, name: str, detect_fn):
        self.name = name
        self.detect_fn = detect_fn

    def detect(self, text: str) -> List[Span]:
        try:
            results = self.detect_fn(text)
            return detector_results_to_spans(results)
        except Exception as e:
            print(f"  [WARN] {self.name} failed on text: {text[:50]}... Error: {e}")
            return []


# ========================
# 主实验
# ========================

def run_detection_experiment():
    # 加载数据
    # 自动定位到 shared/ 目录下的 data/ 文件夹
    _DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    synth_data = load_dataset(os.path.join(_DATA_DIR, "pii_test.jsonl"))
    enron_data = load_dataset(os.path.join(_DATA_DIR, "enron_subset.jsonl"))

    # 初始化检测器
    print("\n[Eval] Initializing detectors...")

    from engine.rule_based import RuleBasedDetector
    rule_detector = RuleBasedDetector()

    try:
        from engine.ner import SpacyNERDetector
        ner_detector = SpacyNERDetector()
        ner_available = True
    except Exception as e:
        print(f"  [WARN] spaCy NER not available: {e}")
        ner_available = False

    if ner_available:
        from engine.ner import CombinedExplicitDetector
        combined_detector = CombinedExplicitDetector()

    # 注册检测器
    detectors = [
        DetectorWrapper("Rule-Only", rule_detector.detect),
    ]
    if ner_available:
        detectors.append(DetectorWrapper("NER-Only", ner_detector.detect))
        detectors.append(DetectorWrapper("Combined (Ours)", combined_detector.detect))

    # ========================
    # 实验 1a：合成数据集
    # ========================
    print("\n" + "=" * 80)
    print("EXPERIMENT 1a: Synthetic PII Dataset")
    print("=" * 80)

    all_results_synth = []

    for detector in detectors:
        print(f"\n[Eval] Running {detector.name}...")

        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_time = 0
        per_type_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        for i, item in enumerate(synth_data):
            text = item["text"]
            gt_spans = entities_to_spans(item["entities"])

            # 运行检测
            t0 = time.perf_counter()
            pred_spans = detector.detect(text)
            t1 = time.perf_counter()
            total_time += (t1 - t0)

            # 评估
            result = evaluate_spans(pred_spans, gt_spans, match_type="overlap")
            total_tp += result["tp"]
            total_fp += result["fp"]
            total_fn += result["fn"]

            # 按类型统计
            gt_by_type = defaultdict(list)
            pred_by_type = defaultdict(list)
            for s in gt_spans:
                gt_by_type[s.label].append(s)
            for s in pred_spans:
                pred_by_type[s.label].append(s)

            all_types = set(list(gt_by_type.keys()) + list(pred_by_type.keys()))
            for typ in all_types:
                type_result = evaluate_spans(
                    pred_by_type.get(typ, []),
                    gt_by_type.get(typ, []),
                    match_type="overlap"
                )
                per_type_metrics[typ]["tp"] += type_result["tp"]
                per_type_metrics[typ]["fp"] += type_result["fp"]
                per_type_metrics[typ]["fn"] += type_result["fn"]

            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(synth_data)}...")

        # 汇总指标
        metrics = compute_metrics(total_tp, total_fp, total_fn)
        avg_latency = total_time / len(synth_data) * 1000

        result_entry = {
            "system": detector.name,
            **metrics,
            "avg_latency_ms": round(avg_latency, 2),
        }
        all_results_synth.append(result_entry)

        print(f"\n  {detector.name} Results:")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1:        {metrics['f1']:.4f}")
        print(f"    FNR:       {metrics['fnr']:.4f}")
        print(f"    Avg Lat:   {avg_latency:.1f} ms")

        # 按类型输出
        print(f"\n    Per-type breakdown:")
        print(f"    {'Type':<25s} {'P':>8s} {'R':>8s} {'F1':>8s} {'Count':>8s}")
        print(f"    {'-'*60}")
        for typ in sorted(per_type_metrics.keys()):
            tm = per_type_metrics[typ]
            t_metrics = compute_metrics(tm["tp"], tm["fp"], tm["fn"])
            count = tm["tp"] + tm["fn"]  # GT count
            print(f"    {typ:<25s} {t_metrics['precision']:>8.3f} "
                  f"{t_metrics['recall']:>8.3f} {t_metrics['f1']:>8.3f} {count:>8d}")

    # 汇总表格
    print("\n" + "=" * 80)
    print("SUMMARY: Synthetic PII Detection")
    print("=" * 80)
    print(f"{'System':<25s} {'P':>8s} {'R':>8s} {'F1':>8s} {'FNR':>8s} {'Lat(ms)':>10s}")
    print("-" * 75)
    for r in all_results_synth:
        print(f"{r['system']:<25s} {r['precision']:>8.4f} {r['recall']:>8.4f} "
              f"{r['f1']:>8.4f} {r['fnr']:>8.4f} {r['avg_latency_ms']:>10.1f}")
    print("=" * 75)

    # ========================
    # 实验 1b：Enron 假阳性率
    # ========================
    print("\n" + "=" * 80)
    print("EXPERIMENT 1b: Enron False Positive Rate")
    print("=" * 80)

    all_results_enron = []

    for detector in detectors:
        print(f"\n[Eval] Running {detector.name} on Enron...")

        total_entities_detected = 0
        detection_counts = Counter()

        for i, item in enumerate(enron_data):
            text = item["text"]
            pred_spans = detector.detect(text)
            total_entities_detected += len(pred_spans)
            for s in pred_spans:
                detection_counts[s.label] += 1

            if (i + 1) % 200 == 0:
                print(f"  Processed {i+1}/{len(enron_data)}...")

        entities_per_email = total_entities_detected / len(enron_data) if enron_data else 0

        result_entry = {
            "system": detector.name,
            "total_detections": total_entities_detected,
            "entities_per_email": round(entities_per_email, 3),
        }
        all_results_enron.append(result_entry)

        print(f"\n  {detector.name} on Enron:")
        print(f"    Total detections: {total_entities_detected}")
        print(f"    Avg per email: {entities_per_email:.3f}")
        print(f"    Detection breakdown:")
        for label, count in detection_counts.most_common():
            print(f"      {label:<25s}: {count}")

    # Enron 汇总
    print("\n" + "=" * 80)
    print("SUMMARY: Enron False Positive Proxy")
    print("=" * 80)
    print(f"{'System':<25s} {'Total Detections':>18s} {'Avg/Email':>12s}")
    print("-" * 60)
    for r in all_results_enron:
        print(f"{r['system']:<25s} {r['total_detections']:>18d} {r['entities_per_email']:>12.3f}")
    print("=" * 60)
    print("Note: Lower avg/email = fewer false positives on clean data")

    # ========================
    # 保存结果
    # ========================
    os.makedirs("results", exist_ok=True)

    results = {
        "synthetic": all_results_synth,
        "enron": all_results_enron,
    }

    with open("results/detection_eval.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Eval] Results saved to results/detection_eval.json")


if __name__ == "__main__":
    run_detection_experiment()
