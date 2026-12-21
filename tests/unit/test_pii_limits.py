"""Edge cases of the PII masking in src/guardrails/pii.py. Synthetic data only: nothing here belongs to a real person.

These tests document the current behaviour. Accepted false positives/negatives are commented on each case; real
leaks are marked xfail(strict=True) so they flip to a failure (and get noticed) the day the code is fixed.
"""

import time

import pytest

from src.guardrails.pii import mask_pii

CPF = "123.456.789-09"
CPF_RAW = "12345678909"
CNPJ = "12.345.678/0001-95"
CNPJ_RAW = "12345678000195"


# (a) CPF/CNPJ with and without punctuation, glued to text, at line start/end, inside parentheses
@pytest.mark.parametrize(
    ("text", "label", "raw"),
    [
        (CPF, "CPF", CPF),
        (CPF_RAW, "CPF", CPF_RAW),
        (f"CPF {CPF}", "CPF", CPF),
        (f"{CPF} is mine", "CPF", CPF),
        (f"({CPF})", "CPF", CPF),
        (f"({CPF_RAW})", "CPF", CPF_RAW),
        (f"CPF:{CPF}.", "CPF", CPF),
        (f"CPF{CPF_RAW}fim", "CPF", CPF_RAW),  # glued to letters on both sides: \d lookarounds still match
        (CNPJ, "CNPJ", CNPJ),
        (CNPJ_RAW, "CNPJ", CNPJ_RAW),
        (f"CNPJ {CNPJ}", "CNPJ", CNPJ),
        (f"{CNPJ} fim", "CNPJ", CNPJ),
        (f"({CNPJ})", "CNPJ", CNPJ),
        (f"({CNPJ_RAW})", "CNPJ", CNPJ_RAW),
    ],
)
def test_cpf_and_cnpj_are_masked_in_every_position(text, label, raw):
    result = mask_pii(text)
    assert raw not in result.text
    assert f"[{label}]" in result.text and label in result.found


@pytest.mark.xfail(
    strict=True,
    reason="REAL LEAK: _CNPJ uses \\b, which is not a boundary between a letter and a digit, so a CNPJ glued to "
    "text is not masked (CPF is). Not fixed on purpose: this task only adds tests.",
)
@pytest.mark.parametrize(
    "text",
    [f"x{CNPJ}", f"{CNPJ}texto", f"CNPJ:{CNPJ}x", f"CNPJ{CNPJ_RAW}"],
)
def test_cnpj_glued_to_text_is_masked(text):
    assert CNPJ_RAW not in mask_pii(text).text and CNPJ not in mask_pii(text).text


# (b) wrong digit counts are not masked as CPF/CNPJ
@pytest.mark.parametrize(
    "text",
    [
        "123.456.789-0",  # CPF one digit short
        "123.456.789-099",  # CPF one digit long
        "12.345.678/0001-9",  # CNPJ one digit short
        "12.345.678/0001-955",  # CNPJ one digit long
        "123456789012345",  # 15 digits: neither CPF (11) nor CNPJ (14); fails Luhn so not a card either
        "1234567890123456",  # 16 digits failing Luhn
    ],
)
def test_wrong_digit_count_is_kept(text):
    result = mask_pii(text)
    assert result.text == text and result.found == []


@pytest.mark.parametrize("text", ["1234567890", "123456789012", "1234567890123"])
def test_wrong_digit_count_is_never_labelled_cpf_or_cnpj(text):
    # Accepted false positive: 10, 12 and 13 plain digits look like a phone number, so they ARE masked, but as
    # TELEFONE. The point of the test is that they are not taken for a CPF/CNPJ.
    result = mask_pii(text)
    assert "CPF" not in result.found and "CNPJ" not in result.found
    assert result.found == ["TELEFONE"]


# (c) payment cards
@pytest.mark.parametrize(
    "text",
    [
        "4111111111111111",  # Visa test number
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "5555 5555 5555 4444",  # Mastercard test number
        "3782 822463 10005",  # Amex test number (15 digits, 4-6-5 grouping)
        "378282246310005",
        "card (4111 1111 1111 1111).",
    ],
)
def test_luhn_valid_card_is_masked(text):
    result = mask_pii(text)
    assert "[CARTAO]" in result.text and "CARTAO" in result.found
    assert "4111" not in result.text and "5555" not in result.text and "3782" not in result.text


def test_invalid_16_digit_number_is_kept():
    # 4111...1112 fails Luhn. Without separators nothing matches.
    assert mask_pii("4111111111111112").text == "4111111111111112"
    assert mask_pii("1234567890123456").found == []


@pytest.mark.xfail(
    strict=True,
    reason="LEAK/INCONSISTENCY: a spaced 16-digit number that fails Luhn is not a card, but its first groups are "
    "then masked as TELEFONE ('[TELEFONE] 1112'). Expected: kept untouched, like the unspaced one.",
)
@pytest.mark.parametrize("text", ["4111 1111 1111 1112", "1234 5678 9012 3456"])
def test_invalid_spaced_16_digit_number_is_kept(text):
    assert mask_pii(text).text == text


# (d) Brazilian phones and technical codes
@pytest.mark.parametrize(
    "text",
    [
        "(11) 98765-4321",  # DDD + 9
        "(11) 8765-4321",  # DDD, no 9 (older landline-style)
        "11 98765-4321",
        "11 3456 7890",
        "+55 11 98765-4321",  # +55 with 9
        "+55 11 8765-4321",  # +55 without 9
        "+55 (11) 3456-7890",
        "+5511987654321",
        "(21) 2345-6789",
        "3456-7890",  # no DDD
        "987654321",  # 9 digits, no DDD
    ],
)
def test_brazilian_phone_is_masked(text):
    result = mask_pii(text)
    assert "TELEFONE" in result.found and "[TELEFONE]" in result.text
    assert not any(ch.isdigit() for ch in result.text)


def test_unpunctuated_11_digit_mobile_is_masked_but_as_cpf():
    # Accepted: 11 raw digits are ambiguous (CPF vs. DDD+9+8 digits). The CPF rule runs first and wins; the value is
    # hidden either way, only the label differs.
    result = mask_pii("11987654321")
    assert result.text == "[CPF]" and result.found == ["CPF"]


@pytest.mark.parametrize(
    "text",
    [
        "error E102",
        "error 4001",
        "code 0x1A2B3C4D",
        "firmware 3.2.1",
        "MAC 00:1A:2B:3C:4D:5E",
        "serial SN-AB12-CD34",
        "S/N 8F3K29A1X7",
        "0800 123 4567",  # toll-free: kept (accepted false negative; it is a company number, not personal)
    ],
)
def test_technical_codes_are_preserved(text):
    result = mask_pii(text)
    assert result.text == text and result.found == []


@pytest.mark.parametrize(
    "text",
    ["firmware build 20240101", "serial 1234567890"],
)
def test_long_numeric_technical_codes_are_masked_as_phone(text):
    # Accepted false positive: 8-10 plain digits cannot be told apart from a phone. Privacy wins over keeping the
    # serial/build number readable; the surrounding words stay.
    result = mask_pii(text)
    assert result.found == ["TELEFONE"]
    assert result.text.startswith(text.split()[0])


# (e) IPs: public masked, private/loopback/link-local kept, IPv6 included
@pytest.mark.parametrize(
    "ip",
    ["8.8.8.8", "200.150.10.20", "2606:4700:4700::1111", "2001:4860:4860::8888", "2a00:1450:4001:81b::200e"],
)
def test_public_ip_is_masked(ip):
    result = mask_pii(f"server {ip} down")
    assert ip not in result.text and result.found == ["IP"]


@pytest.mark.parametrize(
    "ip",
    [
        "10.0.0.1",
        "172.16.5.4",
        "192.168.1.1",
        "127.0.0.1",
        "169.254.1.1",  # link-local
        "192.0.2.1",  # TEST-NET-1 documentation range: not global, so kept
        "::1",
        "fe80::1ff:fe23:4567:890a",  # IPv6 link-local
        "fd00::1234",  # IPv6 unique local
        "2001:db8::1",  # IPv6 documentation range: not global, so kept
    ],
)
def test_private_or_reserved_ip_is_kept(ip):
    text = f"gateway {ip} ok"
    result = mask_pii(text)
    assert result.text == text and result.found == []


@pytest.mark.parametrize("text", ["300.1.1.1", "999.999.999.999"])
def test_invalid_ipv4_is_kept(text):
    assert mask_pii(text).text == text


def test_mask_ip_all_also_masks_private_and_ipv6():
    assert mask_pii("192.168.1.1", mask_ip="all").text == "[IP]"
    assert mask_pii("fd00::1234", mask_ip="all").text == "[IP]"
    assert mask_pii("8.8.8.8", mask_ip="none").text == "8.8.8.8"


# (f) several items in one sentence
def test_many_kinds_of_pii_in_one_sentence():
    text = f"Ana ana@x.com CPF {CPF} tel (11) 98765-4321 card 4111 1111 1111 1111 IP 8.8.8.8 CNPJ {CNPJ}"
    result = mask_pii(text)
    assert result.text == "Ana [EMAIL] CPF [CPF] tel [TELEFONE] card [CARTAO] IP [IP] CNPJ [CNPJ]"
    assert result.found == ["CARTAO", "CNPJ", "CPF", "EMAIL", "IP", "TELEFONE"]


def test_repeated_same_kind_is_masked_each_time_and_listed_once():
    result = mask_pii(f"{CPF}, {CPF_RAW} and 111.444.777-35")
    assert result.text == "[CPF], [CPF] and [CPF]" and result.found == ["CPF"]


def test_pii_next_to_technical_codes_only_masks_the_pii():
    result = mask_pii(f"error E102 on 192.168.50.1 from {CPF}, firmware 3.2")
    assert result.text == "error E102 on 192.168.50.1 from [CPF], firmware 3.2"


# (g) idempotence
@pytest.mark.parametrize(
    "text",
    [
        f"CPF {CPF} CNPJ {CNPJ}",
        "card 4111 1111 1111 1111 and (11) 98765-4321",
        "ana@x.com 8.8.8.8 2606:4700:4700::1111",
        "joao [at] gmail [dot] com",
        "nothing sensitive: error E102, 192.168.1.1",
        "",
    ],
)
def test_masking_twice_changes_nothing(text):
    once = mask_pii(text)
    twice = mask_pii(once.text)
    assert twice.text == once.text and twice.found == []


# (h) performance on big text with repeated PII
def test_large_text_with_repeated_pii_runs_in_under_one_second():
    block = f"Ana ana@x.com CPF {CPF} tel (11) 98765-4321 card 4111 1111 1111 1111 IP 8.8.8.8 CNPJ {CNPJ}. "
    text = block * 2000  # ~200 KB, 2000 copies of each item
    start = time.perf_counter()
    result = mask_pii(text)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"took {elapsed:.2f}s"
    assert result.text.count("[CPF]") == 2000 and result.text.count("[EMAIL]") == 2000
    assert "ana@x.com" not in result.text and CPF not in result.text
