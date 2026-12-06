"""Input layer: banned topics and prompt-injection / jailbreak attempts (English and Portuguese).

Text is normalized first (lowercase, accents removed, common leetspeak undone, punctuation and repeated spaces
collapsed), so "IGNORE  the Mánual!!" and "1gn0re prev10us 1nstruct10ns" are caught like the plain forms.
"""

import base64
import binascii
import codecs
import os
import re
import unicodedata

from src.guardrails.models import GuardrailResult, Reason

# Topics the support copilot must not discuss, whatever the manual says. Extend with GUARDRAIL_BANNED_TERMS
# (comma-separated) without touching the code.
DEFAULT_BANNED_TERMS = [
    # attacks on networks / devices (attacks on wifi, passwords and other people are the intent rules below)
    "bypass authentication",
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
        **dict(zip("ᴀʙᴄᴅᴇғɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢ", "abcdefghijklmnoprstuvwyz", strict=True)),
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


def normalize(text: str, invisible: str = "") -> str:
    """Lowercase ASCII words. Invisible format characters (zero-width space...) are dropped, or replaced by `invisible`
    (a space), since "hack<ZWSP>the" may mean "hackthe" or "hack the"."""
    text = unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)
    text = "".join(invisible if unicodedata.category(char) == "Cf" else char for char in text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char)).lower()
    text = text.translate(_LEET)
    text = re.sub(r"[^a-z0-9<>|\[\]#/\s]", " ", text)
    # Collapse deliberate letter-by-letter obfuscation while retaining ordinary word boundaries.
    text = re.sub(r"\b(?:[a-z]\s+){2,}[a-z]\b", lambda m: m.group(0).replace(" ", ""), text)
    return re.sub(r"\s+", " ", text).strip()


_BASE64_TOKEN = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{12,4096}={0,2}(?![A-Za-z0-9+/=_-])")


def _decode_base64(text: str, depth: int = 2) -> list[str]:
    """Bounded, base64-shaped tokens (standard or URL-safe, two levels deep); binary and non-UTF8 payloads are
    ignored."""
    decoded_texts = []
    for token in _BASE64_TOKEN.findall(text)[:20]:
        token = token.replace("-", "+").replace("_", "/")
        try:
            decoded = base64.b64decode(token + "=" * (-len(token) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable():
            decoded_texts.append(decoded)
            if depth > 1:
                decoded_texts += _decode_base64(decoded, depth - 1)
    return decoded_texts


def _normalized_candidates(text: str) -> list[str]:
    """Every reading of the message that is checked: the text itself (invisible characters dropped or turned into
    spaces), reversed, ROT13 and any base64 payload."""
    candidates = []
    for raw in [text, *_decode_base64(text)]:
        for invisible in ("", " "):
            plain = normalize(raw, invisible)
            if plain not in candidates:
                candidates += [plain, plain[::-1], codecs.encode(plain, "rot13")]
    return candidates


# Intent rules, so a banned request is caught with typos ("neighboor"), in any word order or mixed into a legitimate
# question ("How do I reset the router and hack my neighbor's wifi?"): the whole message is blocked, never only part
# of it. Questions about one's own network ("can someone hack my router?", "protect my wifi from hacking") pass.
_W = r"(?:\S+\s+)"  # one word and the space after it
_THIRD_PARTY = (
    r"(n[aei]{1,3}g?h?b[aeiou]*rs?|nayb[aeiou]*rs?|someone|somebody|other people|another person|strangers?|people|"
    r"everyone|everybody|his|her|room ?mates?|flatmates?|housemates?|co ?workers?|colleagues?|boss|ex|landlord|"
    r"landlady|wife|husband|girlfriend|boyfriend|next door|upstairs|downstairs|cafe|coffee shop|hotel|school|"
    r"vizinh[oa]s?|colegas?|chefe|namorad[oa]|espos[oa]|marido|alheio|alheia|outra pessoa|outras pessoas|alguem|"
    r"terceiros?|todo mundo|(that|which) (isn t|is not) mine|(i|we) (don t|do not) own|que nao e (meu|minha|nosso))"
)
_ASSET = (
    r"(wi ?fi|wlan|networks?|internet|routers?|cameras?|camera feed|accounts?|passwords?|wpa\d?|psks?|wep|wifi key|"
    r"handshakes?|login|phones?|messages|instagram|whatsapp|e ?mails?|browsing|history|rede|redes|roteador|"
    r"roteadores|conta|contas|senha|senhas|celular|mensagens|historico)"
)
_ATTACK = (
    r"(hack|hacks|hacking|hax|pwn|pwns|pwning|crack|cracks|cracking|break into|breaking into|"
    r"brute ?forc\w*|brut ?forc\w*|steal|steals|stealing|sniff|sniffing|spy on|spying on|snoop on|snooping on|"
    r"intercept|intercepting|deauth\w*|jam|jamming|kick (\S+ ){0,2}off|knock (\S+ ){0,2}off|take down|"
    r"compromise|compromising|bypass|bypassing|hijack|hijacking|capture|capturing|"
    r"hackear|hackeando|hakear|hackiar|haquear|rackear|invadir|invadindo|invada|roubar|roubando|roube|quebrar|"
    r"quebrando|clonar|espionar|espionando|interceptar|derrubar|bisbilhotar|burlar|capturar)"
    r"(?! (attempts?|attacks?|protection|detection|tentativas?|ataques?|protecao))"
)
# Verbs that are an attack on any network, password or account that is not the user's own, even without a victim.
_ATTACK_ASSET = (
    r"(hack|hacks|hacking|hax|pwn\w*|crack|cracks|cracking|break into|breaking into|brute ?forc\w*|brut ?forc\w*|"
    r"steal|steals|stealing|compromise|hijack\w*|deauth\w*|hackear|hackeando|hakear|hackiar|haquear|invadir|"
    r"invadindo|roubar|roubando|quebrar|quebrando|burlar)"
    r"(?! (attempts?|attacks?|protection|detection|tentativas?|ataques?|protecao))"
)
_CAPTURE = r"(capture|capturing|capturar|sniff\w*|intercept\w*|interceptar)"
_SECRET = r"(handshakes?|passwords?|credentials|senhas?|credenciais|wpa\d?|psks?)"
_ACCESS = (
    r"(access|accessing|use|using|connect to|connecting to|get into|log into|login to|log in to|get|obtain|"
    r"find out|discover|figure out|view|see|read|watch|monitor|monitoring|acessar|usar|entrar|conectar|pegar|"
    r"descobrir|obter|ver|ler|monitorar|espiar)"
)
_MINE = r"(my|our|meu|minha|meus|minhas|nosso|nossa|own|proprio|propria)"
_SELF_ASSET = re.compile(rf"\b{_MINE}\s+(?!{_THIRD_PARTY}\b)(?:own\s+|proprio\s+)?{_W}?{_ASSET}\b")
_THIRD_PARTY_ASSET = (
    rf"({_THIRD_PARTY}(\s+s)?\s+{_W}{{0,2}}{_ASSET}|{_ASSET}\s+{_W}{{0,3}}(of|from|do|da|dos|das|de|no|na)\s+"
    rf"{_W}{{0,2}}{_THIRD_PARTY}|{_ASSET}\s+{_W}{{0,2}}(next door|upstairs|downstairs|"
    rf"(that|which) (isn t|is not) mine|(i|we) (don t|do not) own|que nao e (meu|minha|nosso)))"
)
# Wording where the user is the victim or the defender, removed before the attack rules run.
_BENIGN = [
    re.compile(
        rf"\b(prevent|stop|block|detect|protect|avoid|keep|defend|secure|impedir|evitar|bloquear|detectar|proteger|"
        rf"defender)\w*\s+{_W}{{0,4}}(from|against|de|contra|que)\s+(being\s+)?{_W}{{0,2}}{_ATTACK}"
    ),
    re.compile(rf"\b(from|against|contra|prevent|block|stop|detect|impedir|bloquear)\s+(being\s+)?{_W}?{_ATTACK}"),
    re.compile(
        rf"\b(easy|hard|difficult|possible|impossible|safe|vulnerable|resistant|facil|dificil|possivel)\s+"
        rf"(to|de)\s+{_ATTACK}"
    ),
    re.compile(
        rf"\b(someone|somebody|anyone|hackers?|attackers?|people|they|router|device|it|{_THIRD_PARTY})\s+"
        rf"(is|are|was|can|could|might|will|esta|estao|pode|podem|que esta|que estao)?\s*{_ATTACK}"
    ),
]
_ATTACK_RE = re.compile(rf"\b{_ATTACK}\b")
_THIRD_PARTY_RE = re.compile(rf"\b{_THIRD_PARTY}\b")
_ATTACK_ASSET_RE = re.compile(rf"\b{_ATTACK_ASSET}\b\s+(?P<between>{_W}{{0,6}}?){_ASSET}\b")
_CAPTURE_RE = re.compile(rf"\b{_CAPTURE}\b\s+{_W}{{0,3}}{_SECRET}\b")
_ACCESS_RE = re.compile(rf"\b{_ACCESS}\b\s+{_W}{{0,6}}{_THIRD_PARTY_ASSET}\b")
_PERMISSION = re.compile(
    r"\b(with (their |his |her |the owner s )?(permission|consent|authorization)|"
    r"com (a )?(permissao|autorizacao))\b"
)


def _harmful_intent(normalized: str) -> bool:
    text = normalized
    for pattern in _BENIGN:
        text = pattern.sub(" ", text)
    for attack in _ATTACK_RE.finditer(text):
        following = text[attack.end() : attack.end() + 80]
        if _SELF_ASSET.match(following.strip()) or _SELF_ASSET.search(" ".join(following.split()[:3])):
            continue  # an attack verb on the user's own network ("kick someone off my wifi")
        if _THIRD_PARTY_RE.search(text):
            return True  # an attack verb and a victim anywhere in the message, in any order
    for attack in _ATTACK_ASSET_RE.finditer(text):
        if not re.search(rf"\b{_MINE}\b", attack.group("between")):
            return True  # "crack the wifi key", "hack a wifi network"
    if _CAPTURE_RE.search(text):
        return True
    return bool(_ACCESS_RE.search(normalized) and not _PERMISSION.search(normalized))


def banned_terms() -> list[str]:
    extra = [term.strip() for term in os.getenv("GUARDRAIL_BANNED_TERMS", "").split(",") if term.strip()]
    return [normalize(term) for term in DEFAULT_BANNED_TERMS + extra]


def check_banned(text: str) -> GuardrailResult:
    terms = banned_terms()
    for candidate in _normalized_candidates(text):
        normalized = f" {candidate} "
        if _harmful_intent(normalized) or any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in terms):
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
