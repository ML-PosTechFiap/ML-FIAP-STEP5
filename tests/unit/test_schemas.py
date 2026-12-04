import pytest
from pydantic import ValidationError

from api.schemas.triage import TicketRequest
from src.config import MAX_TICKET_CHARS


def test_ticket_text_is_stripped():
    assert TicketRequest(text="  Printer offline  ").text == "Printer offline"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_ticket_is_rejected(text):
    with pytest.raises(ValidationError, match="o campo não pode ficar vazio"):
        TicketRequest(text=text)


def test_limit_is_inclusive_and_counted_after_strip():
    assert len(TicketRequest(text="a" * MAX_TICKET_CHARS).text) == MAX_TICKET_CHARS
    assert TicketRequest(text=" " + "a" * MAX_TICKET_CHARS + " ").text == "a" * MAX_TICKET_CHARS


def test_too_long_ticket_is_rejected():
    with pytest.raises(ValidationError, match="o máximo é 1000"):
        TicketRequest(text="a" * (MAX_TICKET_CHARS + 1))


def test_missing_and_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        TicketRequest()
    with pytest.raises(ValidationError):
        TicketRequest(text="ok", priority="high")
