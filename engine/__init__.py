"""Compvisec core data type definitions."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PIIType(str, Enum):
    """Enumeration of Personally Identifiable Information (PII) types."""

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


class RiskLevel(int, Enum):
    """Enumeration of risk severity levels.

    Integer values allow for direct comparison and threshold-based routing.
    """

    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class ActionType(str, Enum):
    """Enumeration of recommended actions based on risk assessment."""

    PASS = "pass"
    AUTO_REDACT = "auto_redact"
    WARN_USER = "warn_user"
    BLOCK = "block"


@dataclass
class PIIEntity:
    """Represents a detected PII entity within a text document."""

    text: str
    label: PIIType
    start: int
    end: int
    confidence: float = 1.0
    source: str = "unknown"


@dataclass
class TopicResult:
    """Represents a detected topic and its associated confidence score."""

    label: str
    confidence: float


@dataclass
class RiskAssessment:
    """Contains the risk evaluation and recommended handling strategy."""

    level: RiskLevel
    action: ActionType
    risk_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Final output container for the Compvisec processing pipeline."""

    original_text: str
    entities: list[PIIEntity] = field(default_factory=list)
    topic: Optional[TopicResult] = None
    style_anomaly_score: float = 0.0
    risk: RiskAssessment = field(
        default_factory=lambda: RiskAssessment(
            level=RiskLevel.SAFE, action=ActionType.PASS
        )
    )
    latency_ms: float = 0.0
    jurisdiction: str = "unknown"