import pandas as pd

from src.ml.preprocessing.dataset import build_dataset
from src.ml.preprocessing.text import clean_text, ticket_text


def test_clean_text_masks_personal_data_and_normalizes():
    text = "Hello <b>Team</b>, write to ana.souza@example.com or call +55 (11) 98765-4321. See https://x.io/a?b=1"
    cleaned = clean_text(text)
    assert "<email>" in cleaned and "<phone>" in cleaned and "<url>" in cleaned
    assert "ana" not in cleaned and "example" not in cleaned and "98765" not in cleaned
    assert cleaned == cleaned.lower()
    assert "  " not in cleaned


def test_clean_text_decodes_html_and_masks_numbers():
    assert clean_text("Order&nbsp;#123 failed &amp; crashed") == "order <num> failed crashed"


def test_clean_text_handles_empty_values():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_ticket_text_joins_subject_and_body():
    assert ticket_text(" VPN down ", "It drops every minute") == "VPN down\nIt drops every minute"
    assert ticket_text(None, "Only body") == "Only body"


def test_build_dataset_filters_language_short_and_duplicate_tickets():
    raw = pd.DataFrame(
        {
            "subject": ["VPN down", "VPN down", "Rechnung", "Hi", None],
            "body": ["It drops every minute", "It drops every minute", "Doppelt bezahlt", "ok", "Refund my order"],
            "queue": ["IT Support", "IT Support", "Billing and Payments", "General Inquiry", None],
            "language": ["en", "en", "de", "en", "en"],
        }
    )
    frame = build_dataset(raw, language="en")
    assert list(frame.columns) == ["text", "clean_text", "label"]
    assert frame["label"].tolist() == ["IT Support"]  # duplicate, German, too short and unlabeled are dropped
