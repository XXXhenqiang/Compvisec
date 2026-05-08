"""ONNX NER inference layer and unified detector wrapper.

Provides a pluggable ONNX-based Named Entity Recognition (NER) pipeline with
Viterbi/BIOES decoding. Currently mocks the inference step; replace `predict()`
with the actual ONNX runtime + tokenizer flow when the model is deployed.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import onnxruntime as ort

from engine import PIIEntity, PIIType
from engine.base import BaseDetector, register_detector
from engine.decoder import BIOESViterbiDecoder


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

    def predict(self, text: str) -> Any:
        """Runs NER forward pass on the input text.

        Args:
            text: Raw input string for inference.

        Returns:
            Model emissions or tag sequence expected by `ViterbiDecoder.decode()`.
            Currently returns an empty list (mock implementation).
        """
        if self._session is None:
            return []

        # TODO: Implement actual ONNX runtime pipeline.
        # Example:
        # tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_name)
        # inputs = tokenizer(text, return_tensors="np", max_length=self._max_length, truncation=True)
        # outputs = self._session.run(None, {self._input_name: inputs["input_ids"]})
        # return outputs[0][0]  # Shape: (seq_len, n_tags)
        return []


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
        self._decoder = BIOESViterbiDecoder()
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

        avg_ms = sum(self._latency_samples) / len(self._latency_samples) * 1000
        return {
            "avg_ms": round(avg_ms, 3),
            "p95_ms": round(avg_ms, 3),  # Approximation for limited samples
            "backend": "onnxruntime",
            "batch_capable": False,
        }

    def detect(self, text: str) -> List[PIIEntity]:
        """Detects PII entities in the given text.

        Executes the full pipeline: ONNX inference → Viterbi decoding →
        confidence filtering → label mapping → PIIEntity construction.

        Args:
            text: Input string to scan for PII.

        Returns:
            List of `PIIEntity` objects that meet the confidence threshold.
        """
        if not text or not text.strip():
            return []

        t0 = time.perf_counter()

        # L1a: Run model inference to get emissions/tags
        bio_tags = self._ner.predict(text)

        # L1b: Decode tags into entity spans
        raw_entities = self._decoder.decode(text, bio_tags)

        # L1c: Filter, map, and construct standardized entities
        entities: List[PIIEntity] = []
        for start, end, label, conf in raw_entities:
            if conf < self._threshold:
                continue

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

        # Record latency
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
        }
        return mapping.get(label_upper, PIIType.OTHER)


# Auto-register the detector upon module import.
register_detector("onnx", ONNXDetector)