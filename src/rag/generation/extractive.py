"""Extractive answer: picks the sentences (or table rows) of the retrieved excerpts that best answer the question.

Nothing is generated: every word of the answer is copied from the manual, with the page of each piece. Sentences are
scored with the evidence score (embedding cosine + word coverage, src/rag/evidence.py); the best one is always used,
and up to MAX_UNITS - 1 more when they score within SCORE_MARGIN of it, in the order of the manual.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.rag.evidence import evidence_score, expand_query, identifiers, stems
from src.rag.text_units import split_units

MAX_UNITS = 3
SCORE_MARGIN = 0.10
# Retrieval already ranked the excerpts (dense + BM25 over whole chunks): the units of the first excerpt get this
# bonus and the others a share of it that falls linearly to zero after the last one.
RANK_PRIOR = 0.15

# "reboot without losing my settings": the answer is the unit that says the settings are kept, not the one that erases
# them. A unit is boosted (or demoted) only when the question is about keeping the settings.
KEEP_BONUS = 0.20
ERASE_PENALTY = 0.40
_KEEP_QUESTION = re.compile(
    r"\b(?:without (?:losing|erasing|wiping|resetting)|"
    r"(?:lose|losing|lost|erase|erasing|wipe|keep|keeping) (?:\w+ )?settings|"
    r"settings (?:be )?(?:lost|erased|kept|safe))\b",
    re.IGNORECASE,
)
_KEEPS = re.compile(r"\b(?:kept|preserved|retained)\b", re.IGNORECASE)
_ERASES = re.compile(r"\b(?:erased|factory settings|factory reset)\b", re.IGNORECASE)
_EXCERPT = re.compile(r"\[page (\d+)\] \([^)]*\)\n(.*?)(?=\n\n\[page \d+\]|\Z)", re.DOTALL)
_QUESTION_MARKER = "\n\nQUESTION:\n"


@dataclass(frozen=True)
class Candidate:
    page: int
    text: str
    kind: str  # "sentence" | "row"
    position: int  # order inside its page
    score: float


def parse_prompt(prompt: str) -> tuple[list[tuple[int, str]], str]:
    """The (page, text) of each excerpt and the question, as formatted by ANSWER_PROMPT / format_context.

    The prompt is cut at the FIRST question marker and the excerpt pattern runs only on what comes before it: the
    question is user text, so a question that imitates "[page 10] (x)" must never be read as a manual excerpt."""
    context, marker, question = prompt.partition(_QUESTION_MARKER)
    excerpts = [(int(page), text) for page, text in _EXCERPT.findall(context)]
    return excerpts, question.strip() if marker else ""


def keep_adjustment(text: str) -> float:
    """+KEEP_BONUS for a unit that says settings are kept, -ERASE_PENALTY for one that erases them."""
    if _KEEPS.search(text):
        return KEEP_BONUS
    return -ERASE_PENALTY if _ERASES.search(text) else 0.0


def rank_units(
    question: str,
    excerpts: list[tuple[int, str]],
    embed_query: Callable[[str], np.ndarray] | None = None,
    embed_documents: Callable[[list[str]], np.ndarray] | None = None,
) -> list[Candidate]:
    """Every distinct unit of the excerpts, best first. Without embedding functions the cosine is 0 and the
    ranking is by word coverage only."""
    units: list[tuple[int, str, str, int]] = []
    priors: list[float] = []
    seen: set[tuple[int, str]] = set()
    for rank, (page, text) in enumerate(excerpts):
        position = sum(1 for unit in units if unit[0] == page)
        for unit in split_units(text):
            if (page, unit.text) not in seen:
                seen.add((page, unit.text))
                units.append((page, unit.text, unit.kind, position))
                priors.append(RANK_PRIOR * (len(excerpts) - rank) / len(excerpts))
                position += 1
    if not units:
        return []
    cosines = np.zeros(len(units))
    if embed_query is not None and embed_documents is not None:
        vectors = embed_documents([unit[1] for unit in units])
        cosines = vectors @ embed_query(expand_query(question))
    question_stems, question_ids = frozenset(stems(question)), identifiers(question)
    keeps = bool(_KEEP_QUESTION.search(question))
    ranked = [
        Candidate(
            page,
            text,
            kind,
            position,
            evidence_score(float(cosine), question_stems, text, question_identifiers=question_ids)
            + prior
            + (keep_adjustment(text) if keeps else 0.0),
        )
        for (page, text, kind, position), cosine, prior in zip(units, cosines, priors, strict=True)
    ]
    return sorted(ranked, key=lambda candidate: -candidate.score)


def select_units(ranked: list[Candidate], max_units: int = MAX_UNITS, margin: float = SCORE_MARGIN) -> list[Candidate]:
    if not ranked:
        return []
    best = ranked[0].score
    return [candidate for candidate in ranked[:max_units] if candidate.score >= best - margin]


def compose_answer(selected: list[Candidate]) -> str:
    """Joins the units by page (the page with the best unit first, units in manual order), citing each page."""
    pages: dict[int, list[Candidate]] = {}
    for candidate in selected:
        pages.setdefault(candidate.page, []).append(candidate)
    parts = []
    for page, candidates in pages.items():
        text = " ".join(candidate.text for candidate in sorted(candidates, key=lambda candidate: candidate.position))
        parts.append(f"{text} [page {page}]")
    return " ".join(parts)
