"""Follow-up questions of /chat: detects them and rewrites them into a complete question, deterministically (no LLM).

Contract (docs of the evaluation set, data/eval/followup.json):

- A complete, independent question is NEVER rewritten ("standalone"). A question is a follow-up only when it has an
  explicit cue (a continuation opening such as "and...", "what about...", an anaphoric pronoun such as "it" or
  "that", or an elliptical opening such as "how many...?") AND little content of its own (at most MAX_OWN_TERMS
  content words) AND no topic of its own (a code or acronym such as "MU-MIMO", "E101"; a word unknown to the manual).
- A follow-up inherits product, intent and terms from the LAST history turn with evidence (its answer cites the
  manual, "[page N]"), from right to left; refusals and answers without a citation are skipped. The inherited text is
  the QUESTION of that turn, never its answer: assistant text sent by the client is not trusted and never becomes
  manual text, retrieval query or prompt. The answers only decide which turn is the anchor.
- "ambiguous": a follow-up with no turn with evidence, a reference without a target ("the second one", "and what
  about that?") or a sentence that is not a question ("ok, thanks"). /chat then asks for more detail.
- Out of scope does not inherit scope: a follow-up that names a topic the manual does not know ("and the recipe for
  chocolate cake?", "and on the Netgear router?") is standalone, so the guards decide on the question as written.

Determinism: pure functions of (question, history, vocabulary); nothing random, no I/O besides the one-off read of the
manual vocabulary when none is given. The caller masks personal data and runs the input guard on every text, and again
on the rewritten question: this module only builds text from what it is given.
"""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from src.config import MAX_TICKET_CHARS
from src.rag.evidence import STOPWORDS, stem
from src.rag.text_units import words

MAX_HISTORY_TURNS = 3
MAX_OWN_TERMS = 3  # a follow-up has at most this many content words of its own
ANCHOR_SEPARATOR = " — "
MIN_ANCHOR_CHARS = 20
MAX_UNKNOWN_WORDS = 1  # plain words of a follow-up that the manual lacks ("the deadline"); more is a topic of its own

FollowupStatus = Literal["standalone", "rewritten", "ambiguous"]

_CITATION = re.compile(r"\[page\s*\d+", re.IGNORECASE)

# Words that carry no topic of their own. English like the manual, plus the Portuguese ones the UI users type.
_PORTUGUESE_STOP = frozenset(
    [
        "a",
        "o",
        "as",
        "os",
        "um",
        "uma",
        "uns",
        "umas",
        "de",
        "do",
        "da",
        "dos",
        "das",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "por",
        "para",
        "pra",
        "com",
        "sem",
        "sobre",
        "e",
        "ou",
        "mas",
        "que",
        "se",
        "eu",
        "voce",
        "meu",
        "minha",
        "meus",
        "minhas",
        "seu",
        "sua",
        "ele",
        "ela",
        "eles",
        "elas",
        "isso",
        "isto",
        "esse",
        "essa",
        "esses",
        "essas",
        "aquilo",
        "disso",
        "nisso",
        "nele",
        "nela",
        "como",
        "quanto",
        "quantos",
        "quantas",
        "quando",
        "onde",
        "qual",
        "quais",
        "quem",
        "porque",
        "tambem",
        "entao",
        "ainda",
        "mais",
        "menos",
        "ja",
        "nao",
        "sim",
        "pode",
        "posso",
        "devo",
        "deve",
        "fazer",
        "faco",
        "tem",
        "tenho",
        "ter",
        "ser",
        "estar",
        "e",
        "eh",
        "foi",
        "vai",
        "vou",
    ]
)
_FILLER = frozenset(
    [
        "long",
        "often",
        "far",
        "much",
        "many",
        "have",
        "has",
        "had",
        "get",
        "got",
        "take",
        "takes",
        "use",
        "uses",
        "used",
        "make",
        "need",
        "needs",
        "want",
        "go",
        "goes",
        "going",
        "happen",
        "happens",
        "happened",
        "work",
        "works",
        "mean",
        "means",
        "tell",
        "say",
        "show",
        "give",
        "explain",
        "please",
        "also",
        "else",
        "more",
        "another",
        "same",
        "time",
        "thing",
        "things",
        "way",
        "one",
        "ones",
        "then",
        "now",
        "still",
        "even",
        "really",
        "fix",
        "fixed",
        "solve",
        "repair",
        "stay",
        "stays",
        "keep",
        "stop",
        "start",
        "change",
        "check",
        "find",
        "open",
        "close",
        "turn",
        "set",
        "setup",
        "configure",
        "enable",
        "disable",
        "connect",
        "long-term",
    ]
)
_ACK = frozenset(
    [
        "ok",
        "okay",
        "thanks",
        "thank",
        "you",
        "great",
        "nice",
        "cool",
        "got",
        "it",
        "hmm",
        "yes",
        "no",
        "sure",
        "right",
        "fine",
        "obrigado",
        "obrigada",
        "valeu",
        "certo",
        "beleza",
        "entendi",
    ]
)
_ORDINALS = frozenset(
    [
        "first",
        "second",
        "third",
        "fourth",
        "last",
        "other",
        "former",
        "latter",
        "primeiro",
        "primeira",
        "segundo",
        "segunda",
        "terceiro",
        "terceira",
        "ultimo",
        "ultima",
        "outro",
        "outra",
    ]
)
# Pronouns that point back at the previous turn. "this/that/these/those" only when no noun follows ("after that").
_PRONOUNS = frozenset(
    ["it", "they", "them", "isso", "isto", "ele", "ela", "eles", "elas", "disso", "nisso", "nele", "nela", "aquilo"]
)
_DEMONSTRATIVES = frozenset(
    [
        "this",
        "that",
        "these",
        "those",
        "esse",
        "essa",
        "esses",
        "essas",
        "este",
        "esta",
        "estes",
        "estas",
        "aquele",
        "aquela",
    ]
)
_WH = frozenset(
    [
        "how",
        "what",
        "why",
        "when",
        "where",
        "which",
        "who",
        "como",
        "quanto",
        "quantos",
        "quantas",
        "quando",
        "onde",
        "qual",
        "quais",
        "quem",
        "porque",
    ]
)
_AUXILIARIES = frozenset(
    [
        "can",
        "could",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "should",
        "may",
        "might",
        "has",
        "have",
    ]
)
_NONCONTENT = STOPWORDS | _PORTUGUESE_STOP | _FILLER | _ACK | _ORDINALS | _PRONOUNS | _DEMONSTRATIVES | _WH

_MARKER = re.compile(
    r"^(?:(?:and|also|but|so|ok|okay|then|e|mas|ok e|entao|tambem)\s+)*"
    r"(?:(?:what|how) about|what if|and if|e se|e sobre|e quanto a|e quanto|e o|e a|e os|e as|e no|e na|and|also|"
    r"but|so|then|e|mas|ok|okay|entao|tambem)\b\s*"
)
_ANAPHORIC_ONE = re.compile(
    r"\b(?:another|the other|a different|the same|that|this|esse|essa|outro|outra) (?:one|ones)\b"
)
# Openings that continue the previous turn by themselves ("how many can I have?", "what should I do then?").
_ELLIPSIS = re.compile(
    r"^(?:how (?:many|much|long|often|far)|why|what (?:then|next|else|should i do|do i do|can i do|happens)|"
    r"then what|and then|which|when|where|por que|quanto|quantos|quantas|quando|onde|qual|"
    r"o que (?:eu )?(?:faco|devo))\b"
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CODE = re.compile(r"[A-Za-z]+\d+[A-Za-z0-9]*")
_NUMERIC_TOKEN = re.compile(r"^\d+(?:\.\d+)?$")
_CODE_TOKEN = re.compile(r"^[a-z]+\d+[a-z0-9]*$")
_ACRONYM = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)*\b")
_STATE_WORDS = frozenset(["on", "off"])
# Verbs that say nothing about the topic of an anchor ("Where should I put the router?" -> "router"). Used only to pick
# the anchor's key terms, so the follow-up detection is not affected.
_EMPTY_VERBS = frozenset(
    ["put", "puts", "putting", "get", "gets", "getting", "make", "makes", "making", "try", "tries", "trying"]
    + ["let", "lets", "keep", "keeps", "give", "gives", "see", "show", "tell", "say", "know", "find", "do", "doing"]
)
# Typed placeholders of the PII mask ([EMAIL], [CPF]...): never a topic term.
_PII_PLACEHOLDER = re.compile(r"\[[A-Z][A-Z0-9_]*\]")
_COLOURS = frozenset(["white", "amber", "red", "green", "blue", "orange", "yellow"])


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str = ""


@dataclass(frozen=True)
class FollowupResolution:
    question: str  # text that goes on to the pipeline (the original one when standalone or ambiguous)
    status: FollowupStatus
    anchor: str | None = None  # the (resolved) question of the turn that was inherited, when rewritten


def has_evidence(answer: str) -> bool:
    """The answer of a history turn cites the manual. Only used to pick the anchor turn, never as text."""
    return bool(_CITATION.search(answer or ""))


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in text if not unicodedata.combining(char))


@lru_cache(maxsize=4)
def _vocabulary_stems(vocabulary: frozenset[str]) -> frozenset[str]:
    return frozenset(stem(word) for word in vocabulary) | vocabulary


@lru_cache(maxsize=1)
def default_vocabulary() -> frozenset[str]:
    """Words of the manuals of this deployment; empty (no topic check) when they cannot be read."""
    try:
        from src.config import MANUALS_DIR
        from src.guardrails.scope import manual_vocabulary
        from src.rag.ingestion.loader import load_manuals

        return manual_vocabulary(document.page_content for document in load_manuals(MANUALS_DIR))
    except Exception:  # noqa: BLE001 - without the manual the check is skipped; the guards still decide
        return frozenset()


def _turn_parts(turn: Mapping[str, Any] | Turn) -> Turn:
    if isinstance(turn, Turn):
        return turn
    if isinstance(turn, Mapping):
        return Turn(str(turn.get("question", "")), str(turn.get("answer", "")))
    return Turn(str(getattr(turn, "question", "")), str(getattr(turn, "answer", "")))


def _content_words(tokens: list[str]) -> list[str]:
    """The words of a question that are neither function words, references nor fillers."""
    return [token for token in tokens if token not in _NONCONTENT and (len(token) >= 2 or token.isdigit())]


def _is_demonstrative_pronoun(tokens: list[str]) -> bool:
    """ "this/that/these/those" with no content word right after it ("restart after that?")."""
    for index, token in enumerate(tokens):
        if token in _DEMONSTRATIVES and (index + 1 >= len(tokens) or tokens[index + 1] in _NONCONTENT):
            return True
    return False


def _has_designator(tokens: list[str]) -> bool:
    """A number right after a content word ("wi-fi 7"): it names something, so it is a topic of its own."""
    return any(
        _NUMERIC_TOKEN.match(token) and tokens[index - 1] not in _NONCONTENT
        for index, token in enumerate(tokens)
        if index > 0
    )


# Generic attributes ("the minimum length"): they qualify a topic, so they never count as a topic of their own.
_ATTRIBUTES = frozenset(["minimum", "maximum", "length", "size", "amount", "limit"])


def _unknown_terms(content: list[str], vocabulary: frozenset[str]) -> list[str]:
    """The content words (not plain numbers) that the manual does not know."""
    if not vocabulary:
        return []
    known = _vocabulary_stems(vocabulary)
    unknown = []
    for word in content:
        if word in _ATTRIBUTES or _NUMERIC_TOKEN.match(word):
            continue
        parts = [part for part in re.split(r"[-!.]", word) if part]
        if not all(part in known or stem(part) in known for part in parts):
            unknown.append(word)
    return unknown


# Client devices and brands people name in a short question ("and on my iPhone?"): never a plain word of the manual.
_DEVICE_NAMES = frozenset(
    ["iphone", "ipad", "mac", "macbook", "pc", "laptop", "tv", "console", "xbox", "playstation", "printer", "alexa"]
)


def _is_name(word: str, question: str) -> bool:
    """The unknown word names something (a device, a brand, a model): typed with a capital letter inside the sentence,
    a known client device, or with digits or hyphens. A plain lower-case word ("deadline") only lacks a place in the
    manual."""
    if word in _DEVICE_NAMES or any(char.isdigit() for char in word) or "-" in word:
        return True
    for match in re.finditer(r"\b" + re.escape(word) + r"\b", unicodedata.normalize("NFKD", question), re.IGNORECASE):
        if match.group(0)[0].isupper() and match.start() > 0 and match.group(0) != match.group(0).lower():
            return True
    return False


def _substitute(anchor: str, content: list[str], original: str) -> str | None:
    """ "and the 2.4?" after "...the 5 GHz band?" -> "...the 2.4 GHz band?"; same for codes (E101 -> E102) and LED
    colours. None when the follow-up is not just a replacement value or the anchor has nothing of that shape."""
    if len(content) == 1 and _NUMERIC_TOKEN.match(content[0]):
        numbers = list(_NUMBER.finditer(anchor))
        if numbers:
            last = numbers[-1]
            return anchor[: last.start()] + content[0] + anchor[last.end() :]
    if len(content) == 1 and _CODE_TOKEN.match(content[0]):
        codes = list(_CODE.finditer(anchor))
        value = next(
            (match.group(0) for match in _CODE.finditer(original) if match.group(0).casefold() == content[0]), ""
        )
        if codes and value:
            last = codes[-1]
            return anchor[: last.start()] + value + anchor[last.end() :]
    colours = [word for word in content if word in _COLOURS]
    if len(colours) == 1:
        found = [match for match in re.finditer(r"[A-Za-z]+", anchor) if match.group(0).casefold() in _COLOURS]
        if found:
            last = found[-1]
            return anchor[: last.start()] + colours[0] + anchor[last.end() :]
    return None


def _topic(anchor: str, question: str) -> str:
    """The key terms of the anchor question (its topic), in order, without function words, references or the words the
    follow-up already has: "How do I update the firmware manually?" -> "update firmware manually"."""
    own = set(_content_words(words(_fold(question))))
    kept: list[str] = []
    for match in re.finditer(r"[A-Za-z0-9][A-Za-z0-9.\-]*", _PII_PLACEHOLDER.sub(" ", anchor)):
        token = match.group(0)
        folded = _fold(token)
        if folded in _EMPTY_VERBS:
            continue
        keep_state = folded in _STATE_WORDS and kept  # "Internet LED off": the state is part of the topic
        if not keep_state and (folded in _NONCONTENT or folded in _AUXILIARIES or len(folded) < 2):
            continue
        if folded in own or token in kept:
            continue
        kept.append(token)
    return " ".join(kept)


def _compose(anchor: str, question: str) -> str:
    """ "<follow-up> (<key terms of the anchor>)", within the question size limit. Only the topic of the anchor is
    inherited, not its whole question: its own intent ("how do I update...") would pull the retrieval off the
    follow-up's intent ("how long does it take?")."""
    topic = _topic(anchor, question)
    if not topic:
        return question
    room = MAX_TICKET_CHARS - len(question) - 3
    if len(topic) > room:
        topic = topic[: max(room, 0)].rsplit(" ", 1)[0] if room >= MIN_ANCHOR_CHARS else ""
    return f"{question} ({topic})" if topic else question


def _classify(question: str, vocabulary: frozenset[str]) -> Literal["standalone", "followup", "ambiguous"]:
    folded = _fold(question)
    tokens = words(folded)
    if not tokens:
        return "ambiguous"
    marker = _MARKER.match(" ".join(tokens))
    rest = tokens[len(marker.group(0).split()) :] if marker else tokens
    content = _content_words(rest)
    if any(token in _ORDINALS for token in rest) and not content:
        return "ambiguous"  # "the second one", "the other one": no target
    no_cue = not marker and not any(token in _WH or token in _PRONOUNS for token in rest)
    if not content and no_cue and rest and all(token in _ACK or token in _NONCONTENT for token in rest):
        return "ambiguous"  # "ok, thanks": not a question
    pronoun = (
        any(token in _PRONOUNS for token in rest)
        or _is_demonstrative_pronoun(rest)
        or bool(_ANAPHORIC_ONE.search(" ".join(tokens)))
    )
    ellipsis = bool(_ELLIPSIS.match(" ".join(rest))) and not content
    interrogative = "?" in question or bool(tokens) and (tokens[0] in _WH or tokens[0] in _AUXILIARIES)
    if not (marker or ellipsis or (pronoun and interrogative)):
        return "standalone"  # no cue, or an order such as "turn it off and on again": complete as it is
    if len(content) > MAX_OWN_TERMS:
        return "standalone"
    if not marker:
        text_letters = [char for char in question if char.isalpha()]
        shouting = bool(text_letters) and all(char.isupper() for char in text_letters)
        acronyms = [] if shouting else [a for a in _ACRONYM.findall(question) if a.casefold() not in _NONCONTENT]
        if acronyms or any(_CODE_TOKEN.match(word) for word in content):
            return "standalone"  # "Does it support MU-MIMO?": complete, the pronoun does not make it a follow-up
    if _has_designator(rest):
        return "standalone"  # "Wi-Fi 7", "channel 36": a name or version of its own, inheriting could misattribute it
    unknown = _unknown_terms(content, vocabulary)
    if len(unknown) > MAX_UNKNOWN_WORDS or any(_is_name(word, question) for word in unknown):
        # A topic of its own that the manual does not know: the guards decide, nothing inherited. One plain
        # word that the manual lacks ("and the deadline?") is not a topic: the follow-up inherits, retrieval decides.
        return "standalone"
    if marker and not content and not any(token in _WH for token in rest):
        return "ambiguous"  # "and what about that?"
    return "followup"


def resolve(
    question: str,
    history: Sequence[Mapping[str, Any] | Turn] | None,
    vocabulary: frozenset[str] | None = None,
) -> FollowupResolution:
    """Complete `question` with the last history turn that has evidence, when it is a follow-up. `history` is oldest
    first ({"question", "answer"} dicts or Turn objects); only the last MAX_HISTORY_TURNS count. `vocabulary` is the
    set of lower-case words of the manual (default: the manuals of this deployment)."""
    vocab = default_vocabulary() if vocabulary is None else vocabulary
    anchors: list[str] = []  # resolved questions of the turns with evidence, oldest first
    for turn in [_turn_parts(item) for item in list(history or [])[-MAX_HISTORY_TURNS:]]:
        resolved = _resolve_with(turn.question, anchors[-1] if anchors else None, vocab)
        if has_evidence(turn.answer) and resolved.status != "ambiguous":
            # Keep the underlying anchor when _compose only appended "(topic)" so a later _substitute
            # ("and 2.4?") replaces into the original question rather than into a parenthesized suffix.
            if resolved.status == "rewritten" and resolved.anchor and resolved.question.startswith(turn.question):
                anchors.append(resolved.anchor)
            else:
                anchors.append(resolved.question)
    return _resolve_with(question, anchors[-1] if anchors else None, vocab)


def _resolve_with(question: str, anchor: str | None, vocabulary: frozenset[str]) -> FollowupResolution:
    kind = _classify(question, vocabulary)
    if kind == "standalone":
        return FollowupResolution(question, "standalone")
    if kind == "ambiguous" or anchor is None:
        return FollowupResolution(question, "ambiguous")
    tokens = words(_fold(question))
    marker = _MARKER.match(" ".join(tokens))
    content = _content_words(tokens[len(marker.group(0).split()) :] if marker else tokens)
    substituted = _substitute(anchor, content, question) if marker else None
    if substituted is not None:
        return FollowupResolution(substituted[:MAX_TICKET_CHARS], "rewritten", anchor)
    composed = _compose(anchor, question)
    if composed == question:
        return FollowupResolution(question, "ambiguous")
    return FollowupResolution(composed, "rewritten", anchor)
