# prepare_enron_subset.py
"""
从 Enron Email Dataset 采样子集，用于测试假阳性率。
"""

import json
import os
import re
from datasets import load_dataset


def clean_email_text(raw: str) -> str:
    """提取邮件正文，去掉 header 和签名"""
    # 去掉 header（空行之前的内容）
    parts = raw.split("\n\n", 1)
    body = parts[-1] if len(parts) > 1 else raw

    # 去掉常见签名模式
    body = re.sub(r'[-_]{3,}.*', '', body, flags=re.DOTALL)
    body = re.sub(r'Sent from my \w+', '', body)
    body = re.sub(r'[\r\n]{3,}', '\n\n', body)

    # 截取合理长度（太长的邮件只取前 500 字符）
    if len(body) > 500:
        body = body[:500]

    return body.strip()


def prepare_enron_subset(
    output_path: str = "enron_subset.jsonl",
    sample_size: int = 1000,
):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    maildir_path = os.path.join(os.path.dirname(current_dir), "data", "maildir")
    dataset = load_dataset("text", data_dir=maildir_path, split="train")

    print(f"[Data] Full dataset size: {len(dataset)}")
    print(f"[Data] Columns: {dataset.column_names}")

    # 看一条样本
    sample = dataset[0]
    print(f"\n[Data] Sample keys: {list(sample.keys())}")
    for key in sample.keys():
        val = sample[key]
        if isinstance(val, str):
            print(f"  {key}: {val[:150]}...")
        else:
            print(f"  {key}: {val}")

    # 采样
    actual_size = min(sample_size, len(dataset))
    sampled = dataset.shuffle(seed=42).select(range(actual_size))

    output = []
    empty_count = 0

    for item in sampled:
        # 兼容不同字段名
        raw_text = item.get("message", item.get("text", item.get("email", "")))
        if not raw_text or not isinstance(raw_text, str):
            empty_count += 1
            continue

        cleaned = clean_email_text(raw_text)

        # 过滤太短的
        if len(cleaned) < 50:
            empty_count += 1
            continue

        output.append({
            "text": cleaned,
            "entities": [],  # 无标注，用于假阳性测试
            "source": "enron",
        })

    with open(output_path, "w", encoding="utf-8") as f:
        for item in output:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n[Data] Saved {len(output)} cleaned emails to {output_path}")
    print(f"[Data] Skipped {empty_count} empty/too-short emails")

    # 打印几个样本看看质量
    print(f"\n[Data] === Sample cleaned emails ===")
    for i in range(min(3, len(output))):
        print(f"\n--- Sample {i+1} ---")
        print(output[i]["text"][:200])


if __name__ == "__main__":
    prepare_enron_subset()
