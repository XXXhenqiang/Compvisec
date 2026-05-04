# engine/stylometric.py
"""
风格编码器 — 基于 sentence-transformer 提取文本风格特征，
用于检测隐式风格泄露。
"""

import os
import numpy as np
from typing import List, Optional

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

from engine import PIIEntity, PIIType


class StyleEncoder:
    """
    轻量级风格编码器。
    使用 sentence-transformer 将文本编码为固定维度向量，
    通过与用户历史 prompt 的平均嵌入比较，计算风格异常分数。
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if not HF_AVAILABLE:
            raise ImportError("transformers and torch required")

        print(f"[StyleEncoder] Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

        self.global_style_mean: Optional[np.ndarray] = None
        self.history_embeddings: List[np.ndarray] = []
        self.max_history = 50

    def encode(self, text: str) -> np.ndarray:
        """将文本编码为风格向量 (384-dim for MiniLM)"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Mean pooling
        attention_mask = inputs["attention_mask"]
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = (
            attention_mask.unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )
        embedding = torch.sum(
            token_embeddings * input_mask_expanded, 1
        ) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        return embedding.squeeze().numpy()

    def compute_anomaly_score(self, text: str) -> float:
        """
        计算文本相对于用户历史风格的异常分数。
        返回 0.0（完全正常）到 1.0（高度异常）。
        """
        if self.global_style_mean is None:
            return 0.0

        embedding = self.encode(text)

        norm_emb = embedding / (np.linalg.norm(embedding) + 1e-9)
        norm_mean = self.global_style_mean / (
            np.linalg.norm(self.global_style_mean) + 1e-9
        )
        cosine_sim = np.dot(norm_emb, norm_mean)

        anomaly_score = max(0.0, 1.0 - cosine_sim)
        return round(float(anomaly_score), 4)

    def update_baseline(self, prompts: List[str]):
        """用用户历史 prompt 更新风格基线"""
        embeddings = []
        for prompt in prompts:
            emb = self.encode(prompt)
            embeddings.append(emb)

        self.history_embeddings.extend(embeddings)

        if len(self.history_embeddings) > self.max_history:
            self.history_embeddings = self.history_embeddings[
                -self.max_history :
            ]

        self.global_style_mean = np.mean(
            self.history_embeddings, axis=0
        )
        print(
            f"[StyleEncoder] Baseline updated with "
            f"{len(self.history_embeddings)} prompts"
        )

    def save_baseline(self, path: str):
        if self.global_style_mean is not None:
            np.save(path, self.global_style_mean)
            print(f"[StyleEncoder] Baseline saved to {path}")

    def load_baseline(self, path: str):
        if os.path.exists(path):
            self.global_style_mean = np.load(path)
            print(f"[StyleEncoder] Baseline loaded from {path}")
        else:
            print(f"[StyleEncoder] No baseline found at {path}")
