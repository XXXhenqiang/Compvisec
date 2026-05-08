"""Compvisec core data type definitions and engine registry initialization.

Defines PII types, risk levels, pipeline results, and initializes the detector
registry. Importing this module triggers automatic registration of all available
detectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

# ============================================
# Core Data Type Definitions
# ============================================

class PIIType(Enum):
    """PII entity type enumeration.

    Members use uppercase names with lowercase string values for clean
    serialization and cross-system compatibility.
    """
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    PERSON = "person"
    ADDRESS = "address"
    DATE_OF_BIRTH = "date_of_birth"
    IP_ADDRESS = "ip_address"
    PASSPORT = "passport"
    HEALTH_CONDITION = "health_condition"
    ORGANIZATION = "organization"
    OTHER = "other"


class RiskLevel(Enum):
    """Risk severity levels for PII exposure assessment.

    Integer values enable direct comparison and threshold-based routing.
    """
    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class ActionType(Enum):
    """Recommended handling actions based on risk evaluation."""
    PASS = "pass"
    AUTO_REDACT = "auto_redact"
    WARN_USER = "warn_user"
    BLOCK = "block"


@dataclass
class PIIEntity:
    """Represents a single detected PII entity.

    Attributes:
        text: The exact matched substring.
        type: Standardized PII category.
        start: Zero-based start index in the source text.
        end: Zero-based end index (exclusive) in the source text.
        confidence: Detection confidence score (0.0 - 1.0).
        source: Identifier of the detector that produced this entity.
    """
    text: str
    type: PIIType
    start: int
    end: int
    confidence: float = 1.0
    source: str 
    @property
    def label(self) -> PIIType:
        return self.type


@dataclass
class TopicResult:
    """Detected document topic with confidence score."""
    label: str
    confidence: float = 0.0


@dataclass
class RiskAssessment:
    """Risk evaluation output and recommended handling strategy.

    Attributes:
        risk_level: Overall severity classification.
        action: Recommended response action.
        risk_score: Normalized risk score (0.0 - 1.0).
        reasons: Human-readable explanations for the risk level.
        hit_rules: List of compliance or heuristic rules triggered.
        suggestions: Actionable mitigation suggestions.
    """
    risk_level: RiskLevel
    action: ActionType
    risk_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    hit_rules: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Standard output container for the Compvisec processing pipeline.

    Maintains backward compatibility while adopting the new field naming
    convention.
    """
    original_text: str = ""
    pii_entities: list[PIIEntity] = field(default_factory=list)
    topic: Optional[TopicResult] = None
    style_anomaly_score: float = 0.0
    risk_assessment: RiskAssessment = field(
        default_factory=lambda: RiskAssessment(
            risk_level=RiskLevel.SAFE, action=ActionType.PASS
        )
    )
    latency_ms: float = 0.0
    jurisdiction: str = "unknown"


@dataclass
class FullPipelineResult(PipelineResult):
    """Extended result containing L1-L7 detailed outputs.

    Inherits all base pipeline fields and exposes raw layer-specific metrics
    for advanced debugging, A/B testing, and observability pipelines.
    """
    l1_entities: list[PIIEntity] = field(default_factory=list)
    l1_detector_name: str = "unknown"
    l1_latency: dict[str, Any] = field(default_factory=dict)


# ============================================
# Engine Registry Initialization
# ============================================
# Note: In a typical project layout, this section belongs in `engine/__init__.py`.
# Kept here per original structure to maintain single-file integrity.

# Public API exports
from engine.base import (
    BaseDetector,
    get_detector,
    list_detectors,
    register_detector,
)

# Trigger auto-registration of detector implementations.
# These imports execute module-level `register_detector()` calls.
# Placed at the bottom to avoid circular dependency issues during module load.
import engine.ner          # noqa: F401  # Registers "spacy"
import engine.onnx_ner     # noqa: F401  # Registers "onnx"

__all__ = [
    "PIIType",
    "RiskLevel",
    "ActionType",
    "PIIEntity",
    "TopicResult",
    "RiskAssessment",
    "PipelineResult",
    "FullPipelineResult",
    "BaseDetector",
    "get_detector",
    "list_detectors",
    "register_detector",
]


from engine.base import BaseDetector, get_detector, register_detector, list_detectors