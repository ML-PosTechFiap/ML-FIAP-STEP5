"""Evidence score of a manual sentence for a question: embedding cosine plus a small bonus for shared words.

The same score picks the sentences of the offline answer and decides whether a question is answerable at all
(relevance guardrail): a question is answerable when some sentence of the retrieved excerpts is similar enough.
Measured on the project's questions it separates in-scope from unrelated questions better than the cosine of whole
chunks, which dilutes one relevant sentence among the others of an 800-character chunk (see the README).
"""

import re

from src.rag.text_units import words

# Weight of the lexical coverage (share of the question's content words found in the sentence) added to the cosine.
COVERAGE_WEIGHT = 0.25
# Added when the sentence contains a code the question names ("E102", "192.168.50.1"): an exact match on an
# identifier is strong evidence that a small embedding model does not see.
IDENTIFIER_BONUS = 0.30

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "again",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "here",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "my",
        "no",
        "not",
        "of",
        "off",
        "on",
        "once",
        "or",
        "our",
        "out",
        "over",
        "should",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "under",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "without",
        "would",
        "yes",
        "you",
        "your",
    }
)
_SUFFIXES = ("ing", "ed", "es", "s")
# Everyday words that name what the manual calls something else ("charger" = the power adapter, "reboot" = restart).
# Applied by stem(), after suffix stripping, to the question and to the manual alike, so both sides use one word.
# stem() is also what src/rag/followup.py uses to match the words of a follow-up with the vocabulary, so a change here
# changes the follow-up rewriter too (measured: dev 0.833 -> 0.944, holdout_v2 0.600 -> 0.667, holdout unchanged).
# Keep the list to words that have ONE meaning in this manual; add a word only with a negative test next to it.
SYNONYMS = {"charger": "adapter", "reboot": "restart"}
# "old / spare / another" mean "a different one" only in front of a charger or adapter ("old firmware" stays "old").
_ANOTHER_ADAPTER = re.compile(r"\b(?:old|spare|another)\b(?=(?:\s+[a-z]+){0,2}\s+(?:charger|adapter)s?\b)")
# Query expansion: the manual's own words appended to the text that gets embedded, for words people use instead of
# them. The question shown to the user is never changed.
EXPANSIONS = {"charger": "power adapter", "reboot": "restart"}
_NUMBER = re.compile(r"^[0-9]")


def stem(word: str) -> str:
    """Cheap suffix stripping ("networks" → "network"); words with digits (E102, 2.4) are kept as they are."""
    if _NUMBER.match(word) or any(char.isdigit() for char in word):
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return SYNONYMS.get(word, word)


def stems(text: str) -> list[str]:
    """Content words of a text (no stop words), stemmed. Repeated words are kept (BM25 needs the counts)."""
    text = _ANOTHER_ADAPTER.sub("different", text.lower())
    return [stem(word) for word in words(text) if word not in STOPWORDS and len(word) > 1]


def expand_query(question: str) -> str:
    """The question plus the manual's wording for everyday words it uses ("charger" → "power adapter")."""
    extra = [EXPANSIONS[word] for word in dict.fromkeys(words(question)) if word in EXPANSIONS]
    return f"{question} ({'; '.join(extra)})" if extra else question


def coverage(question_stems: frozenset[str], text: str) -> float:
    """Share of the question's content words that appear in the text (0 when the question has none)."""
    if not question_stems:
        return 0.0
    return len(question_stems & frozenset(stems(text))) / len(question_stems)


_CODE = re.compile(r"^[a-z]+[0-9]+$|^[0-9]+(\.[0-9]+){2,}$")


def identifiers(text: str) -> frozenset[str]:
    """Code-like tokens: error codes and model names (E102, WPA3, LAN1) and dotted addresses (192.168.50.1)."""
    return frozenset(word for word in words(text) if _CODE.match(word))


def evidence_score(
    cosine: float,
    question_stems: frozenset[str],
    text: str,
    weight: float = COVERAGE_WEIGHT,
    question_identifiers: frozenset[str] = frozenset(),
) -> float:
    """Cosine + weight × word coverage + IDENTIFIER_BONUS when the text has an identifier the question names."""
    bonus = IDENTIFIER_BONUS if question_identifiers & identifiers(text) else 0.0
    return cosine + weight * coverage(question_stems, text) + bonus
