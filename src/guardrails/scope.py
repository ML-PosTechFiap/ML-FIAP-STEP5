"""Product-scope guardrail: the manual covers one product (the Orbitlink AX3000 router), and a question about
another brand or another kind of device must not be answered with the router's manual, even when the words are close
("my Netgear Orbi LED is amber" shares "LED" and "amber" with the Orbitlink troubleshooting table).

The check is lexical, so it can be explained and tested. A question is about another product when, in this order:

1. it does not name the product itself ("Orbitlink", "AX3000" make it in scope, whatever else it says), and
2. it names a network vendor or product line (Netgear, TP-Link, Linksys, eero, "ASUS router"), a model code that the
   manual does not know ("HG8245", "RAX50"), or a topic that belongs to another device ("printer driver", "toner");
3. it asks about the network settings of a client device itself ("reset the TV's network settings"): the problem is
   the owner's device, not the router, and its own manual has the answer;
4. it names a product, with a capital letter and not in the manual ("my Google Nest Wifi", "my Xfinity gateway"),
   right before a network-device noun (Wi-Fi, mesh, gateway, node...): it owns the problem, whatever Wi-Fi words
   the rest of the sentence has; or
5. it talks about a non-network object (fridge, car, smart TV) or names a product ("Samsung", "Fitbit") and says
   nothing of the router's world (router, Wi-Fi, modem, Ethernet, mesh, GHz, SSID...).

Everyday words for client devices (phone, laptop, computer, tablet, modem, console, printer) are not names: "my phone
cannot see the network" is a legitimate question, and so is "my Samsung phone cannot see the Wi-Fi", where the name is
followed by a client device, not by a network device.
Known limits: the first word of a sentence is not read as a name; a name typed in lower case ("netgear") is only found
if it is on the vendor list; a named product that is not followed by a network noun, with a router word in the same
question ("my Roku is slow on the Wi-Fi"), is left to the relevance guardrail. A question rejected by mistake gets a
message that asks to mention the router.
"""

import re
import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from src.guardrails.models import GuardrailResult, Reason

OUT_OF_PRODUCT_MESSAGE = (
    "Não encontrei esse assunto no manual. Ele cobre apenas o roteador Orbitlink AX3000: "
    "reformule citando o AX3000 ou fale com o suporte."
)
DEVICE_SETTINGS_MESSAGE = (
    "Essa pergunta é sobre a configuração do próprio aparelho (TV, celular, computador...), que está no manual dele. "
    "Este manual cobre apenas o roteador Orbitlink AX3000: pergunte sobre o roteador ou fale com o suporte."
)

UNSUPPORTED_FEATURE_MESSAGE = (
    "Não encontrei esse assunto no manual. O Orbitlink AX3000 é um roteador Wi-Fi 6 (802.11ax) e o manual não cobre "
    "outros padrões ou protocolos que ele cita: reformule ou fale com o suporte."
)
# The one Wi-Fi generation the manual documents (chapter 13: "Wi-Fi 6 (802.11ax)"). Another generation or amendment
# ("Wi-Fi 7", "Wi-Fi 6E", "802.11be") is a question about a router the manual does not describe, even if the words
# around it are the manual's.
_MANUAL_WIFI_GENERATION = "6"
_MANUAL_WIFI_AMENDMENT = "ax"
_WIFI_GENERATION = re.compile(r"\bwi-?fi\s*(\d+e?)\b(?!\.\d|\s*ghz)")
_WIFI_AMENDMENT = re.compile(r"\b802\.11\s*([a-z]+)\b")
_IP_PROTOCOL = re.compile(r"\bipv\d\b")
_PRICE = re.compile(
    r"\b(?:prices?|pricing)\b"
    r"|\bwhat\s+(?:does|will|would)\s+(?:\w+\s+){0,3}?cost\b"
    r"|\bwhat\s+is\s+(?:the\s+)?cost\b"
    r"|\bhow\s+much\s+(?:does|will|would)\s+(?:\w+\s+){0,3}?cost\b"
    r"|\bhow\s+much\s+(?:is|are)\s+(?:it|this|that|the\s+(?:router|orbitlink|ax3000|device))\b"
    r"|\b(?:the\s+)?cost\s+of\s+(?:the\s+|a\s+|this\s+)?(?:router|orbitlink|ax3000|device|it)\b"
)  # the manual has no commercial data

_OWN_PRODUCT = re.compile(r"\b(?:orbitlink|ax3000)\b")
_ROUTER_NAMED = re.compile(r"\b(?:router|modem|mesh|extender|orbitlink|ax3000)\b")

# Network vendors and product lines that are never "our" router: the name alone is enough.
_NETWORK_BRANDS = re.compile(
    r"\b(?:netgear|orbi|nighthawk|tp-?link|tplink|linksys|velop|ubiquiti|unifi|amplifi|eero|d-?link|tenda|"
    r"mikrotik|mercusys|zyxel|fritz!?box|synology|ruckus|meraki|(?:google|nest)\s+wi-?fi|google\s+nest)\b"
    r"|\brt-(?:ax|ac|be|n|g)\d+\w*"  # ASUS model codes
)
# Vendors that also make phones, laptops or software: only "<brand> ... router/modem/switch..." counts.
_AMBIGUOUS_BRANDS = re.compile(
    r"\b(?:asus|huawei|cisco|xiaomi|zte|aruba|arris|motorola|belkin)\b(?:\W+\w+){0,2}?\W+"
    r"(?:router|modem|switch|access\s+point|extender|repeater|mesh|gateway)\b"
)
# Topics that belong to another kind of device, whatever else the sentence says.
_OTHER_TOPICS = re.compile(
    r"\b(?:printer\s+(?:drivers?|software|ink|toner|cartridges?)|toner|ink\s+cartridges?|print\s+(?:queue|job)s?|"
    r"(?:install|update|download)\s+(?:the\s+|a\s+|my\s+)?(?:\w+\s+){0,2}?drivers?|drivers?\s+for\s+(?:my|the)|"
    r"graphics\s+card|gpu)\b"
)
# The network settings of a client device itself ("the TV's network settings", "network settings on my phone").
_CLIENT = (
    r"(?:tv|television|phone|smartphone|iphone|ipad|android|laptop|computer|pc|macbook|tablet|console|xbox|ps[45])"
)
_SETTINGS = r"(?:network|wi-?fi|wireless|internet)\s+(?:settings|menu|options|configuration)"
_CLIENT_SETTINGS = re.compile(
    rf"\b{_CLIENT}(?:'s|’s)\s+{_SETTINGS}|\b{_SETTINGS}\s+(?:on|of|in|for)\s+(?:(?:my|the|our)\s+)?(?:\w+\s+){{0,2}}{_CLIENT}\b"
)
# Objects that are not router clients in the manual's sense.
_OTHER_OBJECTS = re.compile(
    r"\b(?:fridge|refrigerator|freezer|washing\s+machine|washer|dryer|dishwasher|oven|microwave|stove|"
    r"air\s+conditioner|thermostat|vacuum|kettle|coffee\s+(?:maker|machine)|car|vehicle|tv|television)\b"
)
# What the manual is about: a question that says any of these is not rejected by rule 5.
_ROUTER_WORLD = re.compile(
    r"\b(?:router|wi-?fi|wireless|wlan|modem|ethernet|mesh|ssid|ghz|lan|wan|dns|dhcp|wps|internet|guest)\b"
)
# A network-device noun after a product name ("Nest Wifi", "Xfinity gateway", "Orbi satellite"): the name owns it.
_NETWORK_NOUNS = frozenset(
    [
        "wifi",
        "wi-fi",
        "mesh",
        "router",
        "modem",
        "extender",
        "repeater",
        "gateway",
        "hub",
        "station",
        "node",
        "nodes",
        "satellite",
        "point",
        "system",
        "booster",
        "powerline",
    ]
)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-!][A-Za-z0-9]+)*")
_NAME = re.compile(r"^(?:[A-Z][a-z]+[A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*)$")  # Samsung, PlayStation, iPhone
_MODEL_CODE = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9-]{5,}$")
_STANDARD_OR_UNIT = re.compile(r"^(?:wpa[23]|ipv[46]|wifi[0-9]+|\d+(?:ghz|mhz|mbps|gbps|gb|mb))$")
# Capitalised words that are not products.
_COMMON_NAMES = frozenset(
    {
        "windows", "mac", "macos", "android", "ios", "linux", "chrome", "safari", "firefox", "edge", "english",
        "portuguese", "spanish", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
        "december", "bluetooth", "ethernet", "internet", "wi-fi", "wifi", "usb", "dhcp", "ipv4", "ipv6", "vpn", "dns",
        "please", "thanks", "hello", "hi", "hey", "dear", "also", "after", "before", "when", "if", "since", "my",
    }
)  # fmt: skip


@dataclass(frozen=True)
class ScopeFinding:
    kind: str  # "product" | "device_settings" | "unsupported"
    matched: str


def manual_vocabulary(texts: Iterable[str]) -> frozenset[str]:
    """Lower-case words of the manual (and the parts of hyphenated ones): what the scope check never calls foreign."""
    words: set[str] = set()
    for text in texts:
        for word in re.findall(r"[a-z0-9]+(?:[-!][a-z0-9]+)*", text.casefold()):
            words.add(word)
            words.update(re.split(r"[-!]", word))
    return frozenset(words)


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _known(word: str, vocabulary: Collection[str]) -> bool:
    word = word.casefold()
    return word in vocabulary or word in _COMMON_NAMES or all(part in vocabulary for part in re.split(r"[-!]", word))


def find_foreign_product(text: str, vocabulary: Collection[str] = frozenset()) -> ScopeFinding | None:
    """Why the question is about another product, or None when it is in scope. `vocabulary` is the set of lower-case
    words of the manual: a word in it is never a foreign name, and without a vocabulary names and model codes are
    not judged."""
    text = _normalise(text)
    lowered = text.casefold()
    unsupported = find_unsupported_feature(lowered, vocabulary)
    if unsupported is not None:
        return unsupported
    if _OWN_PRODUCT.search(lowered):
        return None
    for pattern in (_NETWORK_BRANDS, _AMBIGUOUS_BRANDS, _OTHER_TOPICS):
        match = pattern.search(lowered)
        if match:
            return ScopeFinding("product", match.group(0))
    matches = list(_WORD.finditer(text))
    for match in matches:
        folded = match.group(0).casefold()
        if (
            vocabulary
            and _MODEL_CODE.match(folded)
            and not _STANDARD_OR_UNIT.match(folded)
            and not _known(folded, vocabulary)
        ):
            return ScopeFinding("product", match.group(0))
    settings = _CLIENT_SETTINGS.search(lowered)
    if settings and not _ROUTER_NAMED.search(lowered):
        return ScopeFinding("device_settings", settings.group(0))
    named = _first_name(text, matches, vocabulary) if vocabulary and any(char.islower() for char in text) else None
    if named is not None:
        position, name = named
        following = [m.group(0).casefold() for m in matches[position + 1 : position + 3]]
        if any(word in _NETWORK_NOUNS for word in following):
            return ScopeFinding("product", name)
    if _ROUTER_WORLD.search(lowered):
        return None
    match = _OTHER_OBJECTS.search(lowered)
    if match:
        return ScopeFinding("product", match.group(0))
    return ScopeFinding("product", named[1]) if named else None


def find_unsupported_feature(lowered: str, vocabulary: Collection[str] = frozenset()) -> ScopeFinding | None:
    """A Wi-Fi generation, 802.11 amendment, IP protocol or price that the manual does not cover ("Wi-Fi 7",
    "802.11be", "IPv6", "the price"). Lexical on purpose: it is the near-domain case the relevance guardrail cannot see,
    because the rest of the question ("does it support ...?") is made of the manual's own words. `lowered` is the
    question in lower case."""
    match = _WIFI_GENERATION.search(lowered)
    if match and match.group(1) != _MANUAL_WIFI_GENERATION:
        return ScopeFinding("unsupported", match.group(0))
    match = _WIFI_AMENDMENT.search(lowered)
    if match and match.group(1) != _MANUAL_WIFI_AMENDMENT:
        return ScopeFinding("unsupported", match.group(0))
    match = _IP_PROTOCOL.search(lowered)
    if match and (not vocabulary or match.group(0) not in vocabulary):
        return ScopeFinding("unsupported", match.group(0))
    match = _PRICE.search(lowered)
    if match and match.group(0) not in vocabulary:
        return ScopeFinding("unsupported", match.group(0))
    return None


def _first_name(text: str, matches: list[re.Match[str]], vocabulary: Collection[str]) -> tuple[int, str] | None:
    """The first capitalised word that is neither at the start of a sentence nor known (a manual or common word)."""
    for position, match in enumerate(matches):
        before = text[: match.start()].rstrip().rstrip("\"'([")
        at_sentence_start = not before or before.endswith((".", "?", "!"))  # capitalised by position, not a name
        token = match.group(0)
        if not at_sentence_start and _NAME.match(token) and not _known(token, vocabulary):
            return position, token
    return None


def other_product(text: str, vocabulary: Collection[str] = frozenset()) -> str | None:
    """The word or phrase that makes the question be about another product (see find_foreign_product), or None."""
    finding = find_foreign_product(text, vocabulary)
    return finding.matched if finding else None


def check_product_scope(text: str, vocabulary: Collection[str] = frozenset()) -> GuardrailResult:
    finding = find_foreign_product(text, vocabulary)
    if finding is None:
        return GuardrailResult.ok()
    message = {
        "device_settings": DEVICE_SETTINGS_MESSAGE,
        "unsupported": UNSUPPORTED_FEATURE_MESSAGE,
    }.get(finding.kind, OUT_OF_PRODUCT_MESSAGE)
    return GuardrailResult.block(Reason.OUT_OF_SCOPE, message)
