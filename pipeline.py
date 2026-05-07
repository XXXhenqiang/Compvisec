"""ROSIE Pipeline main process flow.

Maintains backward compatibility with the legacy process() interface
while providing sentence-level real-time processing capabilities.
"""

import time
from typing import Optional

from engine import PipelineResult, RiskLevel
from engine.ner_bridge import CombinedDetector
from engine.context_collector import ContextCollector
from engine.risk_estimator import LeakageRiskEstimator
from engine.compliance_engine import ComplianceRuleEngine
from engine.risk_scorer import UnifiedRiskScorer
from engine.suggestion_generator import RuleBasedSuggestionGenerator
from engine.audit_logger import AuditLogger


class RosiePipeline:
    """Main orchestration pipeline for ROSIE privacy analysis.

    Executes a staged L0-L7 processing flow:
    L0: Context collection & enrichment
    L1: PII detection (Regex + ONNX NER + Viterbi)
    L3: Leakage risk estimation
    L4: Jurisdictional compliance checking
    L5: Unified risk scoring
    L6: Rule-based suggestion generation
    L7: Audit logging
    """

    def __init__(
        self,
        default_jurisdiction: str = "us-ccpa",
        enable_audit: bool = True,
    ) -> None:
        """Initializes all pipeline components.

        Args:
            default_jurisdiction: Default jurisdiction for compliance checks.
            enable_audit: Whether to enable the audit logger.
        """
        self.default_jurisdiction = default_jurisdiction
        self.enable_audit = enable_audit

        self.context_collector = ContextCollector()
        self.detector = CombinedDetector()
        self.risk_estimator = LeakageRiskEstimator()
        self.compliance_engine = ComplianceRuleEngine()
        self.risk_scorer = UnifiedRiskScorer()
        self.suggestion_generator = RuleBasedSuggestionGenerator()
        self.audit_logger = AuditLogger() if enable_audit else None

    def process(self, text: str, jurisdiction: Optional[str] = None) -> PipelineResult:
        """Processes a complete text segment.

        Maintains backward compatibility by forwarding to sentence-level
        processing with an empty context list.

        Args:
            text: The input text to analyze.
            jurisdiction: Override default jurisdiction (e.g., 'eu-gdpr').

        Returns:
            A PipelineResult containing entities, risk assessment, and suggestions.
        """
        target_jurisdiction = jurisdiction or self.default_jurisdiction
        return self.process_sentence(
            text=text, context=[], jurisdiction=target_jurisdiction
        )

    def process_sentence(
        self, text: str, context: list[str], jurisdiction: str
    ) -> PipelineResult:
        """Processes a single text segment with conversational context.

        Args:
            text: The input text to analyze.
            context: List of preceding conversation turns.
            jurisdiction: Target compliance jurisdiction.

        Returns:
            A PipelineResult containing detected entities, risk metrics, and
            actionable suggestions.
        """
        t_start = time.perf_counter()

        # L0: Context enrichment
        enriched_context = self.context_collector.collect(text, context)

        # L1: Explicit PII detection
        entities = self.detector.detect(text)

        # L3: Leakage risk estimation (includes sycophancy/conversational leakage)
        risk_estimate = self.risk_estimator.estimate(
            text=text, entities=entities, context=enriched_context
        )

        # L4: Jurisdictional compliance rule evaluation
        compliance_flags = self.compliance_engine.check(
            entities=entities, jurisdiction=jurisdiction
        )

        # L5: Unified risk scoring
        risk_score, risk_level = self.risk_scorer.score(
            risk_estimate=risk_estimate, compliance_flags=compliance_flags
        )

        # L6: Rule-based rewriting suggestions
        suggestions = self.suggestion_generator.generate(
            entities=entities, risk_level=risk_level
        )

        # L7: Audit logging
        if self.audit_logger:
            self.audit_logger.log(
                text=text,
                entities=entities,
                risk_score=risk_score,
                risk_level=risk_level,
            )

        t_end = time.perf_counter()
        # Latency is tracked internally. Omitted from V1's PipelineResult
        # construction to preserve strict backward compatibility.

        return PipelineResult(
            entities=entities,
            risk_level=risk_level,
            risk_score=risk_score,
            reasons=risk_estimate.get("reasons", []),
            suggestions=suggestions,
        )