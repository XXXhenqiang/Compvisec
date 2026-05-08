"""
L4: 地域合规规则引擎
"""

import yaml
from pathlib import Path
from typing import List

from engine import (
    PIIEntity, TopicResult, RiskAssessment,
    RiskLevel, ActionType, PIIType
)


class ComplianceRuleEngine:

    def __init__(self, rules_dir: str = "shared/regulations/"):
        self.rules = {}
        self._load_rules(rules_dir)

    def _load_rules(self, rules_dir: str):
        rules_path = Path(rules_dir)
        if not rules_path.exists():
            raise FileNotFoundError(f"Rules directory not found: {rules_dir}")

        for yaml_file in rules_path.glob("*.yaml"):
            with open(yaml_file, "r", encoding="utf-8") as f:
                rule_data = yaml.safe_load(f)
                jurisdiction = rule_data.get("jurisdiction", yaml_file.stem).lower()
                self.rules[jurisdiction] = rule_data

        print(
            f"[ComplianceRuleEngine] Loaded {len(self.rules)} jurisdictions: "
            f"{list(self.rules.keys())}"
        )

    def evaluate(
        self,
        jurisdiction: str,
        entities: List[PIIEntity],
        topics: List[TopicResult],
    ) -> RiskAssessment:

        if jurisdiction not in self.rules:
            return RiskAssessment(
                level=RiskLevel.HIGH,
                action=ActionType.WARN_USER,
                reasons=[
                    f"Unknown jurisdiction: {jurisdiction}, "
                    f"applying conservative policy"
                ],
                matched_rules=[],
            )

        rule_set = self.rules[jurisdiction]
        max_risk = RiskLevel.LOW
        actions = []
        reasons = []
        matched_rules = []

        action_mapping = {
            "require_consent_or_exception": "warn_user",
            "notify_user": "warn_user",
            "block": "block",
            "auto_redact": "auto_redact",
            "pass": "pass"
        }

        # 1. 检查显式 PII 规则
        explicit_rules = rule_set.get("explicit_pii", [])
        for entity in entities:
            for rule in explicit_rules:
                # ✅ 提前过滤不匹配项，下方代码执行时变量必已赋值
                if not self._entity_matches_rule(entity, rule):
                    continue

                rule_risk = RiskLevel(rule.get("risk_level", 1))
                action_str = rule.get("action", "warn_user").lower()
                mapped_action = action_mapping.get(action_str, "warn_user")
                rule_action = ActionType(mapped_action)

                if rule_risk.value > max_risk.value:
                    max_risk = rule_risk
                if rule_action not in actions:
                    actions.append(rule_action)
                reasons.append(
                    f"PII '{entity.text}' ({entity.label.value}) "
                    f"matched rule '{rule.get('id', 'unknown')}' "
                    f"-> {rule_action.value}"
                )
                matched_rules.append(rule.get("id", "unknown"))

        # 2. 检查敏感话题规则
        topic_rules = rule_set.get("sensitive_topics", [])
        for topic_result in topics:
            if topic_result.label == "general":
                continue
            for rule in topic_rules:
                # ✅ 提前过滤不匹配项，下方代码执行时变量必已赋值
                if not self._topic_matches_rule(topic_result, rule):
                    continue

                rule_risk = RiskLevel(rule.get("risk_level", 1))
                action_str = rule.get("action", "warn_user").lower()
                mapped_action = action_mapping.get(action_str, "warn_user")
                rule_action = ActionType(mapped_action)

                if rule_risk.value > max_risk.value:
                    max_risk = rule_risk
                if rule_action not in actions:
                    actions.append(rule_action)
                reasons.append(
                    f"Topic '{topic_result.label}' "
                    f"matched rule '{rule.get('id', 'unknown')}' "
                    f"-> {rule_action.value}"
                )
                matched_rules.append(rule.get("id", "unknown"))

        final_action = (
            self._merge_actions(actions) if actions else ActionType.PASS
        )

        return RiskAssessment(
            level=max_risk,
            action=final_action,
            reasons=reasons,
            matched_rules=matched_rules,
        )

    def _entity_matches_rule(self, entity: PIIEntity, rule: dict) -> bool:
        rule_id = rule.get("id", "").lower()
        entity_label = entity.label.value.lower()

        if rule_id == entity_label:
            return True

        label_aliases = {
            "email": ["email", "email_address"],
            "phone": ["phone", "phone_number", "telephone"],
            "ssn": ["ssn", "social_security"],
            "credit_card": ["credit_card", "card_number"],
            "person": ["person", "name", "full_name"],
            "address": ["address", "street_address", "location"],
            "health_condition": [
                "health", "health_condition", "health_data", "medical_info",
                "medication", "medical"
            ],
            "date_of_birth": ["date_of_birth", "dob", "birth_date"],
            "ip_address": ["ip_address", "ip"],
        }

        for canonical, aliases in label_aliases.items():
            if rule_id in aliases and entity_label in aliases:
                return True

        return False
    
    TOPIC_ALIASES = {
        "medical": ["medical", "health_data", "health", "medical_data"],
        "financial": ["financial", "financial_data", "banking"],
        "legal": ["legal", "legal_matter"],
        "political": ["political", "political_opinion"],
        "religious": ["religious", "religious_philosophical_belief"],
        "sexual_orientation": ["sexual_orientation", "sex_life_orientation"],
        "personal_relationship": ["personal_relationship", "family"],
        "employment": ["employment", "workplace"],
        "education": ["education", "academic"],
        "racial_ethnic": ["racial_ethnic", "racial_ethnic_origin"],
        "genetic": ["genetic", "genetic_data"],
        "biometric": ["biometric", "biometric_data"],
        "trade_union": ["trade_union", "trade_union_membership"],
    }

    def _topic_matches_rule(
        self, topic: TopicResult, rule: dict
    ) -> bool:
        rule_topic = rule.get("id", "").lower()
        topic_label = topic.label.lower()

        if rule_topic == topic_label:
            return True
        
        aliases = self.TOPIC_ALIASES.get(topic_label, [])
        if rule_topic in aliases:
            return True
        
        for canonical, alias_list in self.TOPIC_ALIASES.items():
            if rule_topic in alias_list and topic_label == canonical:
                return True
        
        return False

    def _merge_actions(
        self, actions: List[ActionType]
    ) -> ActionType:
        severity_order = [
            ActionType.PASS,
            ActionType.WARN_USER,
            ActionType.AUTO_REDACT,
            ActionType.BLOCK
        ]
        max_idx = 0
        for action in actions:
            try:
                idx = severity_order.index(action)
                if idx > max_idx:
                    max_idx = idx
            except ValueError:
                pass
        return severity_order[max_idx]

    def list_jurisdictions(self) -> List[str]:
        return list(self.rules.keys())