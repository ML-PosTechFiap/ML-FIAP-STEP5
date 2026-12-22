"""Privacy layer (LGPD): personal data is masked BEFORE any text reaches the LLM, and answers are masked again.

Covered: e-mail, CPF, CNPJ, payment card (13–19 digits passing the Luhn check), phone numbers (Brazilian and
international) and, optionally, IPv4 addresses. Order matters: longer, more specific numbers go first so a CNPJ is
not taken for a phone. Private-network IPs (192.168.x.x, 10.x.x.x…) are kept by default because router manuals
legitimately talk about them; set mask_ip="all" to mask every IP.
"""

import ipaddress
import re
from dataclasses import dataclass

# The lookbehind anchors the local part at its start, which keeps matching linear on long runs like "a.a.a.…".
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_CNPJ = re.compile(r"(?<!\d)\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}(?!\d)")
_CPF = re.compile(r"(?<!\d)\d{3}(?:[.\s-]?\d{3}){2}[.\s-]?\d{2}(?!\d)")
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,3}\)?[\s.-]?)?(?:9\s?)?\d{4}[\s.-]?\d{4}(?!\w)")
# Deliberately obfuscated e-mail: "ana[at]example[dot]com", "ana ( at ) example <dot> com", "ana at example dot com",
# "ana at example.com". The words at/dot are only treated as separators inside this shape, never in ordinary
# sentences. Sizes are bounded and the local part is anchored, so matching stays linear on long text.
# Known limitation: "arroba/ponto", fullwidth "＠/．" and spaced symbols ("joao @ gmail . com") are not covered.
_AT_BRACKETED = r"\s{0,8}[\[({<]\s{0,4}at\s{0,4}[\])}>]\s{0,8}"
_DOT_BRACKETED = r"\s{0,8}[\[({<]\s{0,4}dot\s{0,4}[\])}>]\s{0,8}"
_LABEL = r"[\w-]{1,63}"
_OBFUSCATED_EMAIL = re.compile(
    rf"(?<![\w.+-])(?P<local>[\w.+-]{{1,64}})(?P<at>{_AT_BRACKETED}|\s{{1,8}}at\s{{1,8}})"
    rf"(?P<domain>{_LABEL}(?:(?:{_DOT_BRACKETED}|\s{{1,8}}dot\s{{1,8}}|\.){_LABEL}){{1,8}})",
    re.IGNORECASE,
)
_DOT_SPLIT = re.compile(r"\s{1,8}dot\s{1,8}|\.", re.IGNORECASE)
# With a plain "at" the final label must be a common TLD ("joao at gmail.com", "joao at empresa dot co"), which keeps
# phrases like "button at the back" and "look at the dot matrix display" out. "Look at google.com" is masked too:
# harmless for support, and safer for privacy than missing a real address.
_COMMON_TLDS = frozenset(
    {"com", "net", "org", "edu", "gov", "info", "biz", "io", "dev", "co", "me", "ai", "app", "xyz", "online", "tech"}
    | {"br", "uk", "pt", "es", "de", "fr", "it", "us", "ca", "au", "in", "jp", "mx", "ar", "cl", "nl", "ch", "ru", "cn"}
    | {"example"}
)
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
        if explicit:
            found.append("EMAIL")
            return "[EMAIL]"
        # Plain "at": the address ends at the last label that is a TLD, so "joao at gmail.com.Thanks" keeps ".Thanks".
        domain, position, labels = match["domain"], 0, []
        for separator in _DOT_SPLIT.finditer(domain):
            labels.append((domain[position : separator.start()], separator.start()))
            position = separator.end()
        labels.append((domain[position:], len(domain)))
        ends = [end for index, (label, end) in enumerate(labels) if index > 0 and label.lower() in _COMMON_TLDS]
        if not ends:
            return match.group(0)
        found.append("EMAIL")
        return "[EMAIL]" + domain[ends[-1] :]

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
