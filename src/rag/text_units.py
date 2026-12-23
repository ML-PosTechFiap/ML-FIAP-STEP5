"""Splits manual text into answer units: sentences of prose and rows of tables.

The PDF loader returns text with one line per printed line, so a paragraph is wrapped over several lines and a
table row is one line. This module rebuilds the units an extractive answer can quote:

- the section title ("9. Reset and Recovery") is dropped: it is a heading, not a sentence;
- a run of at least MIN_TABLE_ROWS short lines without final punctuation is a table, and each line is one unit
  (the header row, when the first line has no digit and at most 6 words, is dropped: also in a group of exactly
  MIN_TABLE_ROWS lines, where it leaves two rows);
- all other lines are joined and split into sentences.

The table rule is a heuristic over the text, not a layout parser: a wrong guess only changes how finely the text is
cut, never its content.
"""

import re
from dataclasses import dataclass

# Printed lines of the manual's body text are 85–104 characters wide; table rows are shorter.
ROW_MAX_CHARS = 84
MIN_TABLE_ROWS = 3
_SECTION_TITLE = re.compile(r"^\d{1,2}\.\s+\S[^.!?]*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
# A warning ("Do NOT turn off ...") and a short fragment ("Settings are kept.", "The update takes about 5 minutes.")
# belong to the sentence before them: alone they lose what they refer to.
MAX_FRAGMENT_WORDS = 6
_WARNING = re.compile(r"^(?:do not|never|warning|caution)\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


@dataclass(frozen=True)
class Unit:
    text: str  # what an answer quotes
    kind: str  # "sentence" | "row"


def _is_row_like(line: str) -> bool:
    return len(line) <= ROW_MAX_CHARS and line[-1] not in ".;:!?"


def _is_header_row(line: str) -> bool:
    return not any(char.isdigit() for char in line) and len(line.split()) <= 6


def split_units(text: str) -> list[Unit]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and len(lines[0]) <= 60 and _SECTION_TITLE.match(lines[0]):
        lines = lines[1:]
    units: list[Unit] = []
    prose: list[str] = []

    def flush_prose() -> None:
        if prose:
            joined = " ".join(prose)
            sentences: list[str] = []
            for sentence in (part.strip() for part in _SENTENCE_END.split(joined)):
                if sentences and (_WARNING.match(sentence) or len(sentence.split()) <= MAX_FRAGMENT_WORDS):
                    sentences[-1] = f"{sentences[-1]} {sentence}"
                else:
                    sentences.append(sentence)
            units.extend(Unit(sentence, "sentence") for sentence in sentences)
            prose.clear()

    index = 0
    while index < len(lines):
        end = index
        while end < len(lines) and _is_row_like(lines[end]):
            end += 1
        if end - index >= MIN_TABLE_ROWS:
            flush_prose()
            rows = lines[index:end]
            if _is_header_row(rows[0]):
                rows = rows[1:]
            units.extend(Unit(row, "row") for row in rows)
            index = end
        else:
            prose.append(lines[index])
            index += 1
    flush_prose()
    return [unit for unit in units if unit.text]


def words(text: str) -> list[str]:
    """Lower-case word tokens (digits and decimals kept), for lexical matching."""
    return _WORD.findall(text.casefold())
