from dataclasses import dataclass,field
from typing import List,Optional
from enum import Enum

class PIIType(str,Enum):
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
    OTHER = "other"

class RiskLevel(int,Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3

class ActionType(str,Enum):
    PASS = "pass"
    AUTO_REDACT = "auto_redact"
    WARN_USER = "warn_user"
    BLOCK = "block"

@dataclass
class PIIEntity:
    text:str
    label : PIIType
    start:int
    end:int
    confidence:float = 1.0
    source:str = ""


@dataclass
class TopicResult:
    label:str
    confidence:float

@dataclass
class RiskAssessment:
    level:RiskLevel
    action:ActionType
    reasons:List[str] = field(default_factory=list)
    matched_rules:List[str] = field(default_factory=list)

@dataclass
class PipelineResult:
    original_text:str
    entities:List[PIIEntity]
    topic:Optional[TopicResult]
    style_anomaly_score:float
    risk:RiskAssessment
    latency_ms:float
    jurisdiction:str

