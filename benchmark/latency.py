#!/usr/bin/env python3
"""单 sentence 延迟测试：p50/p95/p99"""
import time
import statistics
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

def benchmark_latency(pipeline, sentences: list[str], warmup: int = 10, runs: int = 100) -> dict:
    """返回 {p50, p95, p99, mean}，单位 ms"""
    raise NotImplementedError("TODO: 实现 warmup + 计时 + 统计")

if __name__ == "__main__":
    # TODO: 加载 pipeline，读取测试句子，调用 benchmark_latency
    pass