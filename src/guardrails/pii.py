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
_CPF = re.compile(r"(?<!\d)\d{3}(?:[.\s-]?\d{3}){2}[.\s-]?\d{2}(?!\d)")
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,3}\)?[\s.-]?)?(?:9\s?)?\d{4}[\s.-]?\d{4}(?!\w)")
# Deliberately obfuscated e-mail: "ana[at]example[dot]com", "ana (at) example (dot) com", "ana at example dot com".
# The words at/dot are only treated as separators inside this shape, never in ordinary sentences.
_AT_BRACKETED = r"\s*(?:\[at\]|\(at\)|\{at\})\s*"
_DOT_BRACKETED = r"\s*(?:\[dot\]|\(dot\)|\{dot\})\s*"
_OBFUSCATED_EMAIL = re.compile(
    rf"(?P<local>[\w.+-]+)(?P<at>{_AT_BRACKETED}|\s+at\s+)"
    rf"(?P<domain>[\w-]+(?:(?:{_DOT_BRACKETED}|\s+dot\s+|\.)[\w-]+)+)",
    re.IGNORECASE,
)
_DOT_WORD = re.compile(r"\s+dot\s+", re.IGNORECASE)
# With plain words on both sides ("joao at gmail dot com") the final label must be a common TLD, which keeps
# phrases like "look at the dot matrix display" out.
_COMMON_TLDS = frozenset({"com", "net", "org", "edu", "gov", "info", "biz", "io", "dev", "br", "uk", "example"})
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6 = re.compile(r"(?<![\w:])[0-9a-fA-F:]{3,39}(?![\w:])")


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

    def mask_obfuscated_email(match: re.Match) -> str:
        explicit = re.fullmatch(_AT_BRACKETED, match["at"], re.IGNORECASE) or re.search(
            _DOT_BRACKETED, match["domain"], re.IGNORECASE
        )
        if not explicit:
            tld = re.split(r"\s+dot\s+|\.", match["domain"], flags=re.IGNORECASE)[-1].lower()
            if not _DOT_WORD.search(match["domain"]) or tld not in _COMMON_TLDS:
                return match.group(0)
        found.append("EMAIL")
        return "[EMAIL]"

    masked = _OBFUSCATED_EMAIL.sub(mask_obfuscated_email, text)
    masked = replace(_EMAIL, "EMAIL", masked)
    if mask_ip != "none":
        masked = replace(_IPV4, "IP", masked, is_masked_ip)

        def is_masked_ipv6(value: str) -> bool:
            try:
                address = ipaddress.ip_address(value)
            except ValueError:
                return False
            return address.version == 6 and (mask_ip == "all" or (mask_ip == "public" and address.is_global))

        masked = replace(_IPV6, "IP", masked, is_masked_ipv6)
    masked = replace(_CARD, "CARTAO", masked, _luhn)
    masked = replace(_CNPJ, "CNPJ", masked)
    masked = replace(_CPF, "CPF", masked)
    masked = replace(_PHONE, "TELEFONE", masked, lambda value: len(re.sub(r"\D", "", value)) >= 8)
    return MaskResult(masked, sorted(set(found)))
