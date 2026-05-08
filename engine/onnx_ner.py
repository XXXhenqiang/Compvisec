"""ONNX NER inference layer and unified detector wrapper.

Provides a pluggable ONNX-based Named Entity Recognition (NER) pipeline with
BIO Viterbi decoding. Handles model session initialization, token-level
emission generation, and precise character-span alignment.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from engine import PIIEntity, PIIType
from engine.base import BaseDetector, register_detector
from engine.decoder import BIOViterbiDecoder, BIO_LABEL2ID, BIO_ID2LABEL


class ONNXNER:
    """ONNX NER inference layer.

    Handles model session initialization and token-level emission generation.
    Designed to be consumed by `ViterbiDecoder` in the detection pipeline.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 128,
    ) -> None:
        """Initializes the ONNX inference layer.

        Args:
            model_path: Path to the ONNX model file.
            tokenizer_name: Hugging Face tokenizer identifier for preprocessing.
            max_length: Maximum sequence length for tokenization.
        """
        self.model_path = model_path
        self._tokenizer_name = tokenizer_name
        self._max_length = max_length
        self._session: Optional[ort.InferenceSession] = None
        self._tokenizer = None
        self._tokenizer_lock = threading.Lock()

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)

    def _load_model(self, path: str) -> None:
        """Loads the ONNX model into an InferenceSession.

        Args:
            path: Absolute or relative path to the ONNX model file.
        """
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def predict(self, text: str) -> Dict[str, Any]:
        """Generates token-level emissions and offset mappings for a given text.

        Args:
            text: Raw input string to be processed.

        Returns:
            Dictionary containing `emissions`, `offset_mapping`, `tokens`, and
            `attention_mask`. If the session is uninitialized, returns empty
            structures to allow upstream fallback.
        """
        if self._session is None:
            return {
                "emissions": None,
                "offset_mapping": [],
                "tokens": [],
                "attention_mask": [],
            }

        with self._tokenizer_lock:
            if self._tokenizer is None:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_name)

        enc = self._tokenizer(
            text,
            return_tensors="np",
            max_length=self._max_length,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True,
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        offset_mapping = enc["offset_mapping"][0].tolist()

        # Construct ONNX inputs dynamically based on model signature
        ort_inputs: Dict[str, Any] = {}
        for inp_meta in self._session.get_inputs():
            name_lower = inp_meta.name.lower()
            if "input_id" in name_lower:
                ort_inputs[inp_meta.name] = input_ids
            elif "mask" in name_lower:
                ort_inputs[inp_meta.name] = attention_mask
            else:
                # Fallback for token_type_ids or other auxiliary inputs
                shape = [1] + list(inp_meta.shape[1:])
                ort_inputs[inp_meta.name] = np.zeros(shape, dtype=np.int64)

        ort_outputs = self._session.run(None, ort_inputs)
        emissions = ort_outputs[0][0]

        tokens = self._tokenizer.convert_ids_to_tokens(input_ids[0])
        return {
            "emissions": emissions,
            "offset_mapping": offset_mapping,
            "tokens": tokens,
            "attention_mask": attention_mask[0].tolist(),
        }


class ONNXDetector(BaseDetector):
    """Unified detector interface for ONNX-based NER models.

    Orchestrates model inference, Viterbi decoding, confidence filtering,
    and label mapping. Exposes latency profiling, warmup, and health checks.
    """

    def __init__(
        self,
        model_path: str = "models/distilbert_pii.onnx",
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 128,
        confidence_threshold: float = 0.85,
    ) -> None:
        """Initializes the detector with configurable inference parameters.

        Args:
            model_path: Path to the ONNX model.
            tokenizer_name: Tokenizer identifier for text preprocessing.
            max_length: Tokenization sequence length limit.
            confidence_threshold: Minimum confidence to include an entity.
        """
        self._name = "onnx"
        self._threshold = confidence_threshold
        self._ner = ONNXNER(
            model_path=model_path,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
        )
        self._decoder = BIOViterbiDecoder(BIO_LABEL2ID, BIO_ID2LABEL)
        self._latency_samples: List[float] = []
        self._is_warmed_up = False

    @property
    def name(self) -> str:
        """Returns the detector identifier."""
        return self._name

    @property
    def latency_profile(self) -> Dict[str, Any]:
        """Returns aggregated latency statistics.

        Returns:
            Dictionary containing average/p95 latency (ms), backend name, and
            batch processing capability flag.
        """
        if not self._latency_samples:
            return {
                "avg_ms": 0.0,
                "p95_ms": 0.0,
                "backend": "onnxruntime",
                "batch_capable": False,
            }

        samples_ms = [s * 1000 for s in self._latency_samples]
        avg_ms = sum(samples_ms) / len(samples_ms)
        p95_ms = float(np.percentile(samples_ms, 95)) if len(samples_ms) >= 2 else avg_ms

        return {
            "avg_ms": round(avg_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "backend": "onnxruntime",
            "batch_capable": False,
        }

    def detect(self, text: str) -> List[PIIEntity]:
        """Detects PII entities via ONNX inference, offset alignment, and confidence filtering.

        Args:
            text: Raw input text to scan.

        Returns:
            List of `PIIEntity` objects representing detected spans.
        """
        if not text or not text.strip():
            return []

        t0 = time.perf_counter()

        inference_out = self._ner.predict(text)
        emissions = inference_out.get("emissions")
        if emissions is None:
            return []

        offset_mapping = inference_out["offset_mapping"]
        tokens = inference_out["tokens"]

        raw_entities = self._decoder.decode(emissions, offset_mapping, tokens)

        entities: List[PIIEntity] = []
        for start, end, label, conf in raw_entities:
            if conf < self._threshold:
                continue

            # Boundary validation to prevent tokenizer offset anomalies
            start = max(0, min(start, len(text)))
            end = max(start, min(end, len(text)))

            entities.append(
                PIIEntity(
                    text=text[start:end],
                    type=self._map_label(label),
                    start=start,
                    end=end,
                    confidence=conf,
                    source=self._name,
                )
            )

        # Rolling window latency tracking (last 100 samples)
        self._latency_samples.append(time.perf_counter() - t0)
        if len(self._latency_samples) > 100:
            self._latency_samples.pop(0)

        return entities

    def warmup(self) -> None:
        """Performs a warmup inference to initialize runtime caches."""
        if not self._is_warmed_up:
            self.detect("Rosie ONNX warmup text.")
            self._is_warmed_up = True

    def health_check(self) -> bool:
        """Verifies detector operational status.

        Returns:
            True if a sample inference completes without raising an exception.
        """
        try:
            self.detect("Health check.")
            return True
        except Exception:
            return False

    @staticmethod
    def _map_label(label: str) -> PIIType:
        """Maps raw BIO/BIOES tags to standardized `PIIType` enum members.

        Args:
            label: Raw label string from the decoder.

        Returns:
            Corresponding `PIIType` enum. Defaults to `PIIType.OTHER`.
        """
        label_upper = label.upper()
        mapping: Dict[str, PIIType] = {
            "PER": PIIType.PERSON,
            "PERSON": PIIType.PERSON,
            "EMAIL": PIIType.EMAIL,
            "PHONE": PIIType.PHONE,
            "TEL": PIIType.PHONE,
            "SSN": PIIType.SSN,
            "CREDIT_CARD": PIIType.CREDIT_CARD,
            "CARD": PIIType.CREDIT_CARD,
            "ADDRESS": PIIType.ADDRESS,
            "LOC": PIIType.ADDRESS,
            "DOB": PIIType.DATE_OF_BIRTH,
            "DATE_OF_BIRTH": PIIType.DATE_OF_BIRTH,
            "IP": PIIType.IP_ADDRESS,
            "IP_ADDRESS": PIIType.IP_ADDRESS,
            "PASSPORT": PIIType.PASSPORT,
            "HEALTH": PIIType.HEALTH_CONDITION,
            "ORG": PIIType.ORGANIZATION,
            "ORGANIZATION": PIIType.ORGANIZATION,
        }
        return mapping.get(label_upper, PIIType.OTHER)


# Auto-register the detector upon module import.
register_detector("onnx", ONNXDetector)