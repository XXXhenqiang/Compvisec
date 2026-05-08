"""ROSIE Pipeline main process flow.

Orchestrates L0-L7 privacy analysis stages. Maintains backward compatibility
with the legacy `process()` interface while leveraging a unified detector
registry for pluggable NER backends. Supports runtime detector switching,
latency profiling, and structured audit logging.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional

from engine import (
    BaseDetector,
    PipelineResult,
    RiskAssessment,
    RiskLevel,
    get_detector,
    list_detectors,
)
from engine.audit_logger import AuditLogger
from engine.compliance_engine import ComplianceRuleEngine
from engine.context_collector import ContextCollector
from engine.risk_estimator import LeakageRiskEstimator
from engine.risk_scorer import UnifiedRiskScorer
from engine.suggestion_generator import RuleBasedSuggestionGenerator


class RosiePipeline:
    """Main orchestration pipeline for ROSIE privacy analysis.

    Executes a staged L0-L7 processing flow with a pluggable L1 detection
    backend. Designed for real-time sentence-level processing with
    conversational context enrichment.
    """

    def __init__(
        self,
        detector_name: str = "onnx",
        default_jurisdiction: str = "us-ccpa",
        enable_audit: bool = True,
        rules_dir: str = "shared/regulations/",
    ) -> None:
        """Initializes all pipeline components.

        Args:
            detector_name: Identifier for the L1 PII detector backend.
            default_jurisdiction: Default compliance jurisdiction.
            enable_audit: Whether to enable the audit logger.
            rules_dir: Path to jurisdictional compliance rule files.
        """
        self._default_jurisdiction = default_jurisdiction
        self._enable_audit = enable_audit
        self._rules_dir = rules_dir

        # L1: Initialize detector via unified registry & warmup
        self._detector = self._init_detector(detector_name)

        # L0, L3-L7: Initialize stage components
        self._context_collector = ContextCollector()
        self._risk_estimator = LeakageRiskEstimator()
        self._compliance_engine = ComplianceRuleEngine(rules_dir=self._rules_dir)
        self._risk_scorer = UnifiedRiskScorer()
        self._suggestion_generator = RuleBasedSuggestionGenerator()
        self._audit_logger = AuditLogger() if self._enable_audit else None

    def _init_detector(self, name: str) -> BaseDetector:
        """Validates and initializes a detector from the registry.

        Args:
            name: Detector identifier.

        Returns:
            Warmed-up detector instance.

        Raises:
            ValueError: If the detector name is not registered.
        """
        try:
            detector = get_detector(name)
            detector.warmup()
            return detector
        except Exception as e:
            raise ValueError(
                f"Failed to initialize detector '{name}'. Available: {list_detectors()}"
            ) from e

    def process(
        self, text: str, jurisdiction: Optional[str] = None
    ) -> PipelineResult:
        """Processes a complete text segment.

        Maintains backward compatibility by forwarding to sentence-level
        processing with an empty context list.

        Args:
            text: Input text to analyze.
            jurisdiction: Override default jurisdiction.

        Returns:
            PipelineResult containing entities, risk assessment, and suggestions.
        """
        target_jurisdiction = jurisdiction or self._default_jurisdiction
        return self.process_sentence(
            text=text, context=[], jurisdiction=target_jurisdiction
        )

    def process_sentence(
        self, text: str, context: List[str], jurisdiction: str
    ) -> PipelineResult:
        """Processes a single text segment with conversational context.

        Executes L0-L7 stages in strict sequence.

        Args:
            text: Input text segment.
            context: Preceding conversation turns for enrichment.
            jurisdiction: Target compliance jurisdiction.

        Returns:
            PipelineResult with detected entities, risk metrics, and
            actionable suggestions.
        """
        t_start = time.perf_counter()

        # L0: Context enrichment
        enriched_context = self._context_collector.collect(text, context)

        # L1: Unified PII detection
        entities = self._detector.detect(text)

        # L3: Leakage risk estimation
        risk_estimate: Dict[str, Any] = self._risk_estimator.estimate(
            text=text, entities=entities, context=enriched_context
        )

        # L4: Jurisdictional compliance evaluation
        compliance_flags = self._compliance_engine.check(
            entities=entities, jurisdiction=jurisdiction
        )

        # L5: Unified risk scoring
        risk_score, risk_level = self._risk_scorer.score(
            risk_estimate=risk_estimate, compliance_flags=compliance_flags
        )

        # L6: Rule-based suggestion generation
        suggestions = self._suggestion_generator.generate(
            entities=entities, risk_level=risk_level
        )

        # L7: Audit logging
        if self._audit_logger:
            self._audit_logger.log(
                text=text,
                entities=entities,
                risk_score=risk_score,
                risk_level=risk_level,
            )

        latency_ms = (time.perf_counter() - t_start) * 1000

        return PipelineResult(
            original_text=text,
            entities=entities,
            jurisdiction=jurisdiction,
            latency_ms=round(latency_ms, 2),
            risk=RiskAssessment(
                level=risk_level,
                risk_score=risk_score,
                reasons=risk_estimate.get("reasons", []),
                suggestions=suggestions,
            ),
        )

    def switch_detector(self, name: str) -> None:
        """Runtime hot-switch of the L1 detection backend.

        Useful for A/B testing, fallback strategies, or dynamic routing.

        Args:
            name: Target detector identifier.

        Raises:
            ValueError: If the target detector fails to initialize or warmup.
        """
        self._detector = self._init_detector(name)

    @property
    def active_detector(self) -> str:
        """Returns the currently active detector name."""
        return self._detector.name


def _build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="ROSIE Privacy Analysis Pipeline CLI"
    )
    parser.add_argument("--text", required=True, help="Input text to analyze")
    parser.add_argument(
        "--jurisdiction", default="us-ccpa", help="Compliance jurisdiction"
    )
    # Dynamically fetch available detectors from registry
    available_detectors = list_detectors() or ["onnx", "spacy"]
    parser.add_argument(
        "--detector",
        default="onnx",
        choices=available_detectors,
        help="L1 detector backend",
    )
    parser.add_argument(
        "--no-audit", action="store_true", help="Disable audit logging"
    )
    return parser


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()

    try:
        pipeline = RosiePipeline(
            detector_name=args.detector,
            default_jurisdiction=args.jurisdiction,
            enable_audit=not args.no_audit,
        )
        result = pipeline.process(args.text)

        print(f"✅ Pipeline executed using detector: {pipeline.active_detector}")
        print(f"📊 Risk Level: {result.risk.level.name} (score: {result.risk.risk_score:.3f})")
        print(f"🔍 Entities Found: {len(result.entities)}")
        print(f"⏱️  Latency: {result.latency_ms:.2f}ms")
        if result.risk.suggestions:
            print("💡 Suggestions:")
            for s in result.risk.suggestions:
                print(f"  - {s}")
    except Exception as e:
        print(f"❌ Pipeline execution failed: {e}", exc_info=True)
        raise SystemExit(1)