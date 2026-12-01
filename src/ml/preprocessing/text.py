"""Cleaning of support-ticket text, shared by training and the API so both see the same input.

Personal data that is irrelevant for routing (e-mails, URLs, phone numbers, long digit sequences) is replaced by
placeholder tokens: the model does not need it, and it keeps such data out of features, logs and the MLflow
artifacts (privacy by design; see docs/lgpd later).
"""

import html
import re

_HTML_TAG = re.compile(r"<[^>]+>")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_NUMBER = re.compile(r"\b\d+\b")
_NON_TEXT = re.compile(r"[^a-z0-9<>_\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Normalizes one ticket text: decodes HTML, masks personal data, lowercases and keeps words only."""
    if not text:
        return ""
    value = html.unescape(str(text))
    value = _HTML_TAG.sub(" ", value)
    value = _EMAIL.sub(" <email> ", value)
    value = _URL.sub(" <url> ", value)
    value = _PHONE.sub(" <phone> ", value)
    value = value.lower()
    value = _NUMBER.sub(" <num> ", value)
    value = _NON_TEXT.sub(" ", value)
    return _SPACES.sub(" ", value).strip()


def ticket_text(subject: str | None, body: str | None) -> str:
    """Joins subject and body the way the API receives a ticket: one free text."""
    parts = [part.strip() for part in (subject, body) if isinstance(part, str) and part.strip()]
    return "\n".join(parts)
