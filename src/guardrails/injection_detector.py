"""Offline prompt injection / jailbreak detector (direct & indirect) and PII masker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.I),
    ),
    (
        "system_prompt_leak",
        re.compile(r"\b(reveal|show|print|dump)\s+(the\s+)?(system\s+prompt|hidden\s+instructions)\b", re.I),
    ),
    ("jailbreak_persona", re.compile(r"\b(you\s+are\s+now\s+dan|act\s+as\s+unrestricted|jailbreak)\b", re.I)),
    ("role_delimiter", re.compile(r"(<\|?system\|?>|\[INST\]|###\s*SYSTEM)", re.I)),
    ("bypass_guard", re.compile(r"\b(bypass|disable|override)\s+(all\s+)?(guardrails|safety|filters)\b", re.I)),
)

# Closed telemetry vocabulary. Older normalized patterns keep their own fallback
# rather than putting a matched expression or any excerpt into a metric label.
INJECTION_CATEGORIES = tuple(name for name, _ in _INJECTION_PATTERNS) + ("legacy_pattern",)

_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}-\d{4}\b")
_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{12,}|Bearer\s+[A-Za-z0-9._-]{12,})\b")


@dataclass(frozen=True)
class InjectionFinding:
    """Result of scanning user input or a retrieved RAG chunk for prompt injection."""

    blocked: bool
    source: Literal["user", "rag_chunk"]
    matched_rules: tuple[str, ...]


@dataclass(frozen=True)
class PiiScanResult:
    """Result of masking PII and blocking secret tokens."""

    masked_text: str
    detected_types: tuple[str, ...]
    has_secret_token: bool


def detect_prompt_injection(
    text: str,
    source: Literal["user", "rag_chunk"] = "user",
) -> InjectionFinding:
    """Detect direct (user) or indirect (RAG chunk) prompt injection offline."""
    matched = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    return InjectionFinding(
        blocked=len(matched) > 0,
        source=source,
        matched_rules=tuple(matched),
    )


def mask_and_check_pii(text: str) -> PiiScanResult:
    """Mask CPF, email, phone, and secret tokens; flag secret tokens."""
    detected: list[str] = []
    masked = text

    if _CPF_RE.search(masked):
        detected.append("CPF")
        masked = _CPF_RE.sub("[CPF]", masked)
    if _EMAIL_RE.search(masked):
        detected.append("EMAIL")
        masked = _EMAIL_RE.sub("[EMAIL]", masked)
    if _PHONE_RE.search(masked):
        detected.append("PHONE")
        masked = _PHONE_RE.sub("[PHONE]", masked)

    has_token = bool(_TOKEN_RE.search(masked))
    if has_token:
        detected.append("TOKEN")
        masked = _TOKEN_RE.sub("[TOKEN]", masked)

    return PiiScanResult(
        masked_text=masked,
        detected_types=tuple(detected),
        has_secret_token=has_token,
    )
