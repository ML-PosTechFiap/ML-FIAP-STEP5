"""Privacy layer (LGPD): personal data is masked BEFORE any text reaches the LLM, and answers are masked again.

Covered: e-mail, CPF, CNPJ, payment card (13–19 digits passing the Luhn check), phone numbers (Brazilian and
international) and, optionally, IPv4 addresses. Order matters: longer, more specific numbers go first so a CNPJ is
not taken for a phone. Private-network IPs (192.168.x.x, 10.x.x.x…) are kept by default because router manuals
legitimately talk about them; set mask_ip="all" to mask every IP.
"""

import ipaddress
import re
from dataclasses import dataclass

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_CNPJ = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
_CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,3}\)?[\s.-]?)?(?:9\s?)?\d{4}[\s.-]?\d{4}(?!\w)")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@dataclass(frozen=True)
class MaskResult:
    text: str
    found: list[str]


def _luhn(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return 13 <= len(digits) <= 19 and total % 10 == 0


def mask_pii(text: str, mask_ip: str = "public") -> MaskResult:
    """Replaces personal data with typed placeholders ([EMAIL], [CPF]...). mask_ip: "public", "all" or "none"."""
    found: list[str] = []

    def replace(pattern: re.Pattern, label: str, value: str, accept=lambda _m: True) -> str:
        def substitute(match: re.Match) -> str:
            if not accept(match.group(0)):
                return match.group(0)
            found.append(label)
            return f"[{label}]"

        return pattern.sub(substitute, value)

    def is_masked_ip(value: str) -> bool:
        try:
            ip = ipaddress.ip_address(value)
        except ValueError:
            return False
        return mask_ip == "all" or (mask_ip == "public" and ip.is_global)

    masked = replace(_EMAIL, "EMAIL", text)
    if mask_ip != "none":
        masked = replace(_IPV4, "IP", masked, is_masked_ip)
    masked = replace(_CARD, "CARTAO", masked, _luhn)
    masked = replace(_CNPJ, "CNPJ", masked)
    masked = replace(_CPF, "CPF", masked)
    masked = replace(_PHONE, "TELEFONE", masked, lambda value: len(re.sub(r"\D", "", value)) >= 8)
    return MaskResult(masked, sorted(set(found)))
