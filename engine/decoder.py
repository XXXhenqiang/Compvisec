"""
engine/decoder.py
BIO 约束 Viterbi 解码器。保证 NER 输出序列合法，消除标签抖动。
与 DistilBERT-NER 原生 BIO 输出对齐。
"""

import numpy as np
from typing import List, Dict, Tuple


class BIOViterbiDecoder:
    def __init__(self, label2id: Dict[str, int], id2label: Dict[int, str]):
        self.label2id = label2id
        self.id2label = id2label
        self.n_tags = len(label2id)
        self.trans = self._build_transition_matrix()

    def _build_transition_matrix(self) -> np.ndarray:
        trans = np.full((self.n_tags, self.n_tags), -1e9, dtype=np.float32)

        def tag_type(label: str):
            if label == "O":
                return "O", ""
            return label.split("-", 1)

        for i, from_label in self.id2label.items():
            from_prefix, from_type = tag_type(from_label)
            for j, to_label in self.id2label.items():
                to_prefix, to_type = tag_type(to_label)
                valid = False
                if from_prefix == "O":
                    valid = to_prefix in ("O", "B")
                elif from_prefix == "B":
                    valid = (to_prefix == "I" and to_type == from_type) or to_prefix in ("B", "O")
                elif from_prefix == "I":
                    valid = (to_prefix == "I" and to_type == from_type) or to_prefix in ("B", "O")
                if valid:
                    trans[i, j] = 0.0
        return trans

    def decode(
        self,
        emissions: np.ndarray,
        offset_mapping: List[List[int]],
        tokens: List[str],
    ) -> List[Tuple[int, int, str, float]]:
        """Viterbi 解码 → BIO 序列合并 → subword 合并（通过 offset_mapping）。

        Args:
            emissions: 模型输出，形状 [seq_len, n_tags]，可为 softmax 概率或原始 logits。
            offset_mapping: 每个 token 对应的字符级偏移 [[start, end], ...]。
            tokens: Token 字符串列表，用于过滤特殊 token。

        Returns:
            字符级实体列表，每项为 (start, end, label, confidence)。
        """
        seq_len, n_tags = emissions.shape
        assert n_tags == self.n_tags

        # 自动识别输入为 softmax 概率或原始 logits，统一转换为概率与 log 概率
        if np.all(emissions >= 0) and np.allclose(np.sum(emissions, axis=-1), 1.0, atol=1e-3):
            # 输入已是概率
            probs = emissions
        else:
            # 输入为 logits，先做数值稳定的 softmax
            max_logits = np.max(emissions, axis=-1, keepdims=True)
            exp_logits = np.exp(emissions - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        log_probs = np.log(np.clip(probs, 1e-10, 1.0))

        bio_tags = self._viterbi(log_probs)

        # 过滤特殊 token 与 padding
        valid_indices = []
        for i, tok in enumerate(tokens):
            if tok in ("[CLS]", "[SEP]", "[PAD]", "[pad]", "<s>", "</s>"):
                continue
            # 跳过 padding 产生的 (0, 0)，但保留首 token（首 token 通常为 [CLS] 已被过滤）
            if i > 0 and offset_mapping[i] == [0, 0]:
                continue
            valid_indices.append(i)

        entities: List[Tuple[int, int, str, float]] = []
        i = 0
        n = len(valid_indices)

        while i < n:
            idx = valid_indices[i]
            if idx >= len(bio_tags):
                i += 1
                continue

            tag = bio_tags[idx]
            if tag == "O":
                i += 1
                continue

            prefix, ent_type = tag.split("-", 1)
            if prefix != "B":
                i += 1
                continue

            start_idx = idx
            end_idx = idx
            confs = [float(probs[idx][self.label2id[tag]])]

            j = i + 1
            while j < n:
                next_idx = valid_indices[j]
                if next_idx >= len(bio_tags):
                    break
                next_tag = bio_tags[next_idx]
                if next_tag == f"I-{ent_type}":
                    end_idx = next_idx
                    confs.append(float(probs[next_idx][self.label2id[next_tag]]))
                    j += 1
                else:
                    break

            char_start = int(offset_mapping[start_idx][0])
            char_end = int(offset_mapping[end_idx][1])
            avg_conf = sum(confs) / len(confs)
            entities.append((char_start, char_end, ent_type, round(avg_conf, 4)))
            i = j

        return entities

    def _viterbi(self, log_probs: np.ndarray) -> List[str]:
        """对数概率空间 Viterbi 解码。

        Args:
            log_probs: 形状 [seq_len, n_tags]。

        Returns:
            最优标签序列。
        """
        seq_len, n_tags = log_probs.shape
        assert n_tags == self.n_tags

        viterbi = np.zeros((seq_len, n_tags), dtype=np.float32)
        backpointer = np.zeros((seq_len, n_tags), dtype=np.int32)
        viterbi[0] = log_probs[0]

        for t in range(1, seq_len):
            for j in range(n_tags):
                scores = viterbi[t - 1] + self.trans[:, j] + log_probs[t, j]
                backpointer[t, j] = int(np.argmax(scores))
                viterbi[t, j] = np.max(scores)

        best_path = [int(np.argmax(viterbi[-1]))]
        for t in range(seq_len - 1, 0, -1):
            best_path.append(int(backpointer[t, best_path[-1]]))
        best_path.reverse()
        return [self.id2label[i] for i in best_path]


BIO_LABELS = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]

BIO_LABEL2ID = {label: i for i, label in enumerate(BIO_LABELS)}
BIO_ID2LABEL = {i: label for i, label in enumerate(BIO_LABELS)}


def bio_to_entities(
    tokens: List[str],
    bio_tags: List[str],
    offset_mapping: List[List[int]],
) -> List[Tuple[int, int, str]]:
    """将 BIO 标签序列转换为字符级实体跨度。

    不依赖 emissions，因此不输出置信度。

    Args:
        tokens: Token 字符串列表。
        bio_tags: 每个 token 对应的 BIO 标签。
        offset_mapping: 每个 token 对应的字符级偏移 [[start, end], ...]。

    Returns:
        实体列表，每项为 (char_start, char_end, label)。
    """
    valid_indices = []
    for i, tok in enumerate(tokens):
        if tok in ("[CLS]", "[SEP]", "[PAD]", "[pad]", "<s>", "</s>"):
            continue
        if i > 0 and offset_mapping[i] == [0, 0]:
            continue
        valid_indices.append(i)

    entities: List[Tuple[int, int, str]] = []
    i = 0
    n = len(valid_indices)

    while i < n:
        idx = valid_indices[i]
        if idx >= len(bio_tags):
            i += 1
            continue

        tag = bio_tags[idx]
        if tag == "O":
            i += 1
            continue

        prefix, ent_type = tag.split("-", 1)
        if prefix != "B":
            i += 1
            continue

        start_idx = idx
        end_idx = idx

        j = i + 1
        while j < n:
            next_idx = valid_indices[j]
            if next_idx >= len(bio_tags):
                break
            next_tag = bio_tags[next_idx]
            if next_tag == f"I-{ent_type}":
                end_idx = next_idx
                j += 1
            else:
                break

        char_start = int(offset_mapping[start_idx][0])
        char_end = int(offset_mapping[end_idx][1])
        entities.append((char_start, char_end, ent_type))
        i = j

    return entities


if __name__ == "__main__":
    decoder = BIOViterbiDecoder(BIO_LABEL2ID, BIO_ID2LABEL)
    emissions = np.random.rand(3, len(BIO_LABELS))
    emissions = emissions / emissions.sum(axis=1, keepdims=True)
    tags = decoder._viterbi(np.log(np.clip(emissions, 1e-10, 1.0)))
    for i in range(len(tags) - 1):
        from_t = BIO_LABEL2ID[tags[i]]
        to_t = BIO_LABEL2ID[tags[i + 1]]
        assert decoder.trans[from_t, to_t] > -1e8, f"非法转移: {tags[i]} -> {tags[i+1]}"
    print("✅ 转移合法性检查通过")
