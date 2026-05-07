"""
engine/onnx_ner.py
ONNX NER 推理层。今日 MOCK，明日替换为真实 ONNX 模型。
"""

import numpy as np
import os
from typing import List, Dict
from engine.decoder import BIOESViterbiDecoder, BIOES_LABEL2ID, BIOES_ID2LABEL, bioes_to_entities


class ONNXNER:
    """
    DistilBERT-base NER (ONNX INT8) 推理。
    当前 MOCK：返回空列表。明日接入真实模型后替换 predict()。
    """
    
    TYPE_MAP = {
        "PER": "person",
        "LOC": "address",
        "ORG": "organization",
    }

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.decoder = BIOESViterbiDecoder(BIOES_LABEL2ID, BIOES_ID2LABEL)
        self._session = None
        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
    
    def _load_model(self, path: str):
        import onnxruntime as ort
        # 优先尝试 GPU， fallback CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self._session = ort.InferenceSession(path, providers=providers)
        self.input_name = self._session.get_inputs()[0].name
        self.output_name = self._session.get_outputs()[0].name

    def predict(self, text: str) -> List[Dict]:
        """
        MOCK 实现。真实实现需：
        1. tokenizer(text, return_tensors="np", padding=True, truncation=True, max_length=128)
        2. session.run([output_name], {input_name: inputs})
        3. decoder.decode(emissions[0]) -> bioes_tags
        4. bioes_to_entities(tokens, bioes_tags)
        """
        if self._session is None:
            return []
        
        # TODO: 真实 ONNX 推理
        # from transformers import AutoTokenizer
        # tokenizer = AutoTokenizer.from_pretrained("dslim/distilbert-base-NER")
        # inputs = tokenizer(text, return_tensors="np", max_length=128, truncation=True)
        # outputs = self._session.run(None, {self.input_name: inputs["input_ids"]})
        # emissions = outputs[0][0]  # (seq_len, n_tags)
        # bioes_tags = self.decoder.decode(emissions)
        # tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        # entities = bioes_to_entities(tokens, bioes_tags)
        # return entities
        return []