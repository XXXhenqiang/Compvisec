"""
engine/decoder.py
BIOES 约束 Viterbi 解码器。保证 NER 输出序列合法，消除标签抖动。
"""

import numpy as np
from typing import List, Dict, Tuple


class BIOESViterbiDecoder:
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
                    valid = to_prefix in ("O", "B", "S")
                elif from_prefix == "B":
                    valid = (to_prefix in ("I", "E")) and (to_type == from_type)
                elif from_prefix == "I":
                    valid = (to_prefix in ("I", "E")) and (to_type == from_type)
                elif from_prefix in ("E", "S"):
                    valid = to_prefix in ("O", "B", "S")
                if valid:
                    trans[i, j] = 0.0
        return trans

    def decode(self, emissions: np.ndarray) -> List[str]:
        seq_len, n_tags = emissions.shape
        assert n_tags == self.n_tags
        log_emissions = np.log(np.clip(emissions, 1e-10, 1.0))
        viterbi = np.zeros((seq_len, n_tags), dtype=np.float32)
        backpointer = np.zeros((seq_len, n_tags), dtype=np.int32)
        viterbi[0] = log_emissions[0]

        for t in range(1, seq_len):
            for j in range(n_tags):
                scores = viterbi[t - 1] + self.trans[:, j] + log_emissions[t, j]
                backpointer[t, j] = int(np.argmax(scores))
                viterbi[t, j] = np.max(scores)

        best_path = [int(np.argmax(viterbi[-1]))]
        for t in range(seq_len - 1, 0, -1):
            best_path.append(int(backpointer[t, best_path[-1]]))
        best_path.reverse()
        return [self.id2label[i] for i in best_path]


BIOES_LABELS = [
    "O",
    "PER-B", "PER-I", "PER-E", "PER-S",
    "LOC-B", "LOC-I", "LOC-E", "LOC-S",
    "ORG-B", "ORG-I", "ORG-E", "ORG-S",
]

BIOES_LABEL2ID = {label: i for i, label in enumerate(BIOES_LABELS)}
BIOES_ID2LABEL = {i: label for i, label in enumerate(BIOES_LABELS)}


def bioes_to_entities(tokens: List[str], bioes_tags: List[str]) -> List[Dict]:
    entities = []
    i = 0
    n = len(bioes_tags)
    while i < n:
        tag = bioes_tags[i]
        if tag == "O":
            i += 1
            continue
        prefix, ent_type = tag.split("-", 1)
        if prefix == "S":
            entities.append({
                "text": tokens[i], "type": ent_type,
                "start_idx": i, "end_idx": i + 1
            })
            i += 1
        elif prefix == "B":
            start = i
            i += 1
            while i < n and bioes_tags[i] in (f"{p}-{ent_type}" for p in ("I", "E")):
                i += 1
            entities.append({
                "text": " ".join(tokens[start:i]), "type": ent_type,
                "start_idx": start, "end_idx": i
            })
        else:
            i += 1
    return entities


if __name__ == "__main__":
    decoder = BIOESViterbiDecoder(BIOES_LABEL2ID, BIOES_ID2LABEL)
    emissions = np.random.rand(3, len(BIOES_LABELS))
    emissions = emissions / emissions.sum(axis=1, keepdims=True)
    tags = decoder.decode(emissions)
    for i in range(len(tags) - 1):
        from_t = BIOES_LABEL2ID[tags[i]]
        to_t = BIOES_LABEL2ID[tags[i + 1]]
        assert decoder.trans[from_t, to_t] > -1e8, f"非法转移: {tags[i]} -> {tags[i+1]}"
    print("✅ 转移合法性检查通过")