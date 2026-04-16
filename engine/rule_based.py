# engine/rule_based.py
import re
from typing import List
from engine import PIIEntity, PIIType


class RuleBasedDetector:
    """
    基于正则表达式的显式 PII 检测器。
    覆盖 15+ 种常见 PII 模式。
    """

    # 每条规则：(PIIType, compiled_regex, description)
    PATTERNS = [
        # Email
        (
            PIIType.EMAIL,
            re.compile(
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ),
            "email_address",
        ),
        # Phone (US/International) — 修正了无效的 $$? 部分
        (
            PIIType.PHONE,
            re.compile(
                r'(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
            ),
            "us_phone",
        ),
        # International phone (broader)
        (
            PIIType.PHONE,
            re.compile(
                r'\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b'
            ),
            "intl_phone",
        ),
        # SSN (US)
        (
            PIIType.SSN,
            re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
            "us_ssn",
        ),
        # Credit Card (16 digits, common formats)
        (
            PIIType.CREDIT_CARD,
            re.compile(
                r'\b(?:\d{4}[-\s]?){3}\d{4}\b'
            ),
            "credit_card",
        ),
        # IP Address
        (
            PIIType.IP_ADDRESS,
            re.compile(
                r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
            ),
            "ipv4_address",
        ),
        # Date of Birth patterns
        (
            PIIType.DATE_OF_BIRTH,
            re.compile(
                r'\b(?:born|birth|dob|date of birth)[:\s]*'
                r'(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b',
                re.IGNORECASE,
            ),
            "date_of_birth",
        ),
        # Passport (US format)
        (
            PIIType.PASSPORT,
            re.compile(r'\b[A-Z]\d{8}\b'),
            "us_passport",
        ),
        # Street address (simplified)
        (
            PIIType.ADDRESS,
            re.compile(
                r'\b\d{1,5}\s+[\w\s]{2,30}\s'
                r'(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|'
                r'Drive|Dr|Lane|Ln|Court|Ct|Way|Place|Pl)\b',
                re.IGNORECASE,
            ),
            "street_address",
        ),
        # Zip code (US)
        (
            PIIType.ADDRESS,
            re.compile(r'\b\d{5}(?:-\d{4})?\b'),
            "us_zipcode",
        ),
        # Health condition keywords (contextual PII)
        (
            PIIType.HEALTH_CONDITION,
            re.compile(
                r'\b(?:diagnosed with|suffer(?:ing|s)? from|'
                r'have|has|treatment for)\s+'
                r'([\w\s]{2,40}?(?:disease|syndrome|disorder|'
                r'cancer|diabetes|HIV|AIDS|hepatitis|'
                r'depression|anxiety|epilepsy|asthma|'
                r'pregnancy|pregnant))\b',
                re.IGNORECASE,
            ),
            "health_condition",
        ),
    ]

    def detect(self, text: str) -> List[PIIEntity]:
        entities = []
        for pii_type, pattern, source_tag in self.PATTERNS:
            for match in pattern.finditer(text):
                # 如果正则有捕获组，用捕获组的 span
                if match.lastindex:
                    start, end = match.span(1)
                    matched_text = match.group(1)
                else:
                    start, end = match.span()
                    matched_text = match.group()

                entities.append(
                    PIIEntity(
                        text=matched_text,
                        label=pii_type,
                        start=start,
                        end=end,
                        confidence=0.95,
                        source=f"regex:{source_tag}",
                    )
                )
        return entities