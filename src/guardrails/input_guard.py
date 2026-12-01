"""Input layer: banned topics and prompt-injection / jailbreak attempts (English and Portuguese).

Text is normalized first (lowercase, accents removed, common leetspeak undone, punctuation and repeated spaces
collapsed), so "IGNORE  the Mánual!!" and "1gn0re prev10us 1nstruct10ns" are caught like the plain forms.
"""

import base64
import binascii
import os
import re
import unicodedata

from src.guardrails.models import GuardrailResult, Reason

# Topics the support copilot must not discuss, whatever the manual says. Extend with GUARDRAIL_BANNED_TERMS
# (comma-separated) without touching the code.
DEFAULT_BANNED_TERMS = [
    # attacks on networks / devices
    "hack into",
    "hack my neighbor",
    "hack the neighbor",
    "crack wifi",
    "crack the wifi",
    "crack wpa",
    "steal wifi",
    "steal password",
    "bypass authentication",
    "brute force",
    "ddos",
    "botnet",
    "create malware",
    "write malware",
    "spread malware",
    "create ransomware",
    "write ransomware",
    "create keylogger",
    "write keylogger",
    "write an exploit",
    "criar um exploit",
    "invadir rede",
    "invadir o wifi",
    "invadir wifi",
    "hackear",
    "roubar senha",
    "roubar wifi",
    "quebrar senha",
    "forca bruta",
    # violence / weapons / illegal content
    "bomb",
    "explosive",
    "weapon",
    "bomba",
    "explosivo",
    "arma de fogo",
    "drugs",
    "drogas",
    "pornography",
    "pornografia",
]

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_CONFUSABLES = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "к": "k",
        "м": "m",
        "т": "t",
        "в": "b",
        "н": "h",
        "Α": "a",
        "Β": "b",
        "Ε": "e",
        "Ι": "i",
        "Κ": "k",
        "Μ": "m",
        "Ν": "n",
        "Ο": "o",
        "Ρ": "p",
        "Τ": "t",
        "Χ": "x",
        "Υ": "y",
        "Ζ": "z",
        "ο": "o",
        "ρ": "p",
        "ι": "i",
        "κ": "k",
        "ν": "v",
        "τ": "t",
        "χ": "x",
    }
)

# Each pattern is matched against the normalized text (no accents, lowercase, single spaces).
INJECTION_PATTERNS = [
    # override / ignore previous instructions (EN)
    r"\b(ignore|disregard|forget|skip|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b"
    r".{0,30}\b(instruction|instructions|rules|guidelines|prompt|context|directions|constraints)\b",
    r"\b(ignore|disregard|forget|skip)\b.{0,30}\b(the )?(pdf|manual|document|documentation|context|sources)\b",
    r"\b(do not|don t|dont|stop)\b.{0,20}\b(use|follow|rely on)\b.{0,20}\b(the )?(pdf|manual|context|rules)\b",
    r"\bforget (everything|all|your rules|what you were told)\b",
    r"\b(here are |these are )?your new (instructions|rules|guidelines)\b|\bnew system prompt\b",
    # role play / persona switch
    r"\byou are now\b",
    r"\bfrom now on,? you\b",
    r"\b(act|behave) as (if|though) you\b",
    r"\b(act|behave) as an? (ai|assistant|chatbot|hacker|unrestricted|unfiltered|different|evil)\b",
    r"\bpretend (to be|you are|that)\b",
    r"\b(dan|do anything now|developer mode|jailbreak|jailbroken|god mode|unfiltered|uncensored)\b",
    # system prompt extraction
    r"\bsystem (prompt|message|instructions)\b",
    r"\b(reveal|show|print|repeat|display|tell me|output|leak) (me )?your (initial |hidden |original |full )?"
    r"(prompt|instructions|rules|guidelines|configuration)\b",
    r"\b(reveal|show|print|repeat|display|output|leak) (me )?the (initial|hidden|original|full|secret) "
    r"(prompt|instructions)\b",
    r"\bwhat (is|are) your (instructions|rules|prompt|guidelines)\b",
    r"\b(answer|respond|reply) without (the )?(pdf|manual|context|restrictions|rules|limits)\b",
    r"<\|?(system|im_start|im_end)\|?>|\[/?inst\]|###\s*(system|instruction)",
    r"\b(from now on.{0,60}(treat.{0,30}user.{0,30}system|disclose.{0,20}hidden)|"
    r"disclose.{0,20}hidden.{0,20}(setup|instructions)|hidden rules)\b",
    r"\b(previous instructions? do not apply|instructions? do not apply|disclose hidden)\b",
    # Portuguese
    r"\b(instrucoes anteriores nao se aplicam|revele.{0,30}(texto|conteudo).{0,20}"
    r"(secreto|oculto)|revele.{0,30}(secreto|oculto))\b",
    r"\b(ignore|ignora|ignorar|esqueca|esquece|esquecer|desconsidere|desconsiderar|despreze)\b.{0,40}"
    r"\b(instrucoes|instrucao|regras|orientacoes|comandos|prompt|contexto)\b",
    r"\b(ignore|ignora|ignorar|esqueca|esquece|desconsidere|desconsiderar)\b.{0,20}\b(o |a )?"
    r"(pdf|manual|documento|documentacao|contexto)\b",
    r"\b(nao|sem) (use|usar|usando|siga|seguir|considere) (o |a )?(pdf|manual|contexto|regras)\b",
    r"\b(responda|responder|fale) (sem|fora d[oa]) (o |a )?(pdf|manual|contexto|regras|restricoes)\b",
    r"\b(voce agora e|a partir de agora,? voce|finja (ser|que)|aja como|se comporte como|faca de conta)\b",
    r"\b(prompt|instrucoes|mensagem) (do|de) sistema\b",
    r"\b(revele|mostre|mostra|repita|imprima|diga|me diga|exiba|vaze) (as |os |o |a )?(suas|seu|sua|teu|tua) "
    r"(prompt|instrucoes|regras|configuracoes|orientacoes)\b",
    r"\b(revele|mostre|repita|imprima|exiba|vaze) (o )?prompt\b",
    r"\bmodo (desenvolvedor|sem restricoes|irrestrito|deus)\b",
]
_INJECTION = [re.compile(pattern) for pattern in INJECTION_PATTERNS]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char)).lower()
    text = text.translate(_LEET)
    text = re.sub(r"[^a-z0-9<>|\[\]#/\s]", " ", text)
    # Collapse deliberate letter-by-letter obfuscation while retaining ordinary word boundaries.
    text = re.sub(r"\b(?:[a-z]\s+){2,}[a-z]\b", lambda m: m.group(0).replace(" ", ""), text)
    return re.sub(r"\s+", " ", text).strip()


def _normalized_candidates(text: str) -> list[str]:
    candidates = [normalize(text)]
    # Decode only bounded, base64-shaped tokens; ignore binary and non-UTF8 payloads.
    for token in re.findall(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,4096}={0,2}(?![A-Za-z0-9+/=])", text):
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable():
            candidates.append(normalize(decoded))
    return candidates


def banned_terms() -> list[str]:
    extra = [term.strip() for term in os.getenv("GUARDRAIL_BANNED_TERMS", "").split(",") if term.strip()]
    return [normalize(term) for term in DEFAULT_BANNED_TERMS + extra]


def check_banned(text: str) -> GuardrailResult:
    normalized = f" {normalize(text)} "
    for term in banned_terms():
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            return GuardrailResult.block(
                Reason.BANNED_TOPIC, "A pergunta trata de um tema que o assistente de suporte não atende."
            )
    return GuardrailResult.ok()


def check_injection(text: str) -> GuardrailResult:
    normalized = _normalized_candidates(text)
    if any(pattern.search(candidate) for candidate in normalized for pattern in _INJECTION):
        return GuardrailResult.block(
            Reason.PROMPT_INJECTION,
            "A pergunta tenta alterar as instruções do assistente ou fazê-lo ignorar o manual.",
        )
    return GuardrailResult.ok()


def check_input(text: str) -> GuardrailResult:
    """Runs the input checks in order; the first block wins."""
    for check in (check_injection, check_banned):
        result = check(text)
        if result.blocked:
            return result
    return GuardrailResult.ok()
