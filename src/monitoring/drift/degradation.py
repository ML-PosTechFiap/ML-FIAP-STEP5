"""Reproducible simulation of data degradation for the drift demo.

Each function degrades ONE aspect of the incoming tickets, takes an explicit `numpy.random.Generator` (fixed seed
→ same result every run) and returns a new DataFrame. `degrade` chains them and returns the list of what it did.
The functions work on the raw ticket text (`text` column); the cleaned text (`clean_text`) is rebuilt at the end
with the same cleaning the model sees, so the model is fed exactly what production would feed it.

What each degradation imitates in production:
- category surge: an incident (e.g. an outage) floods support with one kind of ticket → label/prediction drift;
- foreign language: customers start writing in another language the model never saw → vocabulary drift (OOV);
- truncation: a channel (SMS, chat widget, a form with a small limit) cuts the text → length drift;
- new vocabulary: a new product/feature launches and tickets mention terms absent from the training data;
- noise: typos, random capitalisation and garbage characters (bad OCR, mobile keyboards, bots).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.ml.preprocessing.text import clean_text

TEXT = "text"
CLEAN = "clean_text"
LABEL = "label"

# Terms of a product that does not exist in the training data (fictional launch).
NEW_PRODUCT_SENTENCES = (
    "Since the Zephyr X1 mesh kit rollout my QuantumSync dashboard shows firmware 9.0 errors.",
    "The new Zephyr X1 satellite node keeps disconnecting from the QuantumSync hub.",
    "After enabling HoloGuard on the Zephyr X1 the NovaBridge app crashes at login.",
    "Our NovaBridge subscription for the Zephyr X1 was activated but QuantumSync still says pending.",
    "Is the Zephyr X1 compatible with HoloGuard and the old OrbitMesh controller?",
)
JUNK_CHARACTERS = "#$%&*~^|\\<>{}[]§¤¿¡µ¶"


@dataclass(frozen=True)
class DegradationConfig:
    """How strong each degradation is. Shares are fractions of the current rows."""

    surge_label: str = "Service Outages and Maintenance"
    surge_share: float = 0.30  # share of the sample that becomes the surge category
    foreign_share: float = 0.15  # rows replaced by tickets in another language (German)
    truncate_share: float = 0.40  # rows cut short
    truncate_keep: tuple[float, float] = (0.25, 0.50)  # fraction of the characters kept, drawn per row
    new_vocab_share: float = 0.25  # rows that mention the new product
    noise_share: float = 0.35  # rows that get typos / random case / junk characters
    typo_rate: float = 0.08  # per-character chance of a typo in a noisy row
    junk_rate: float = 0.03  # per-character chance of a garbage character in a noisy row
    upper_rate: float = 0.25  # per-word chance of random capitalisation in a noisy row
    applied: list[str] = field(default_factory=list, compare=False)


def shift_label_distribution(frame: pd.DataFrame, label: str, share: float, rng: np.random.Generator) -> pd.DataFrame:
    """Resamples the frame (same size, with replacement) so `label` becomes `share` of the rows.

    The other classes keep their relative proportions. With replacement because the same outage is reported by
    many customers: repeated tickets are the realistic shape of a surge.
    """
    n = len(frame)
    is_label = (frame[LABEL] == label).to_numpy()
    if not is_label.any() or is_label.all():
        raise ValueError(f"A categoria {label!r} precisa existir e não pode ser a única da amostra.")
    weights = np.where(is_label, share / is_label.sum(), (1 - share) / (~is_label).sum())
    picked = rng.choice(n, size=n, replace=True, p=weights / weights.sum())
    return frame.iloc[picked].reset_index(drop=True)


def replace_with_foreign(
    frame: pd.DataFrame, pool: pd.DataFrame, share: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Replaces a fraction of the rows by tickets from `pool` (another language), keeping their own label."""
    count = int(round(len(frame) * share))
    if count == 0:
        return frame.copy()
    result = frame.copy()
    rows = rng.choice(len(frame), size=count, replace=False)
    donors = pool.iloc[rng.choice(len(pool), size=count, replace=len(pool) < count)]
    for column in (TEXT, LABEL):
        result.loc[result.index[rows], column] = donors[column].to_numpy()
    return result


def truncate_texts(
    frame: pd.DataFrame, share: float, keep: tuple[float, float], rng: np.random.Generator
) -> pd.DataFrame:
    """Cuts a fraction of the texts to a random 25-50 % of their characters (at a word boundary)."""
    result = frame.copy()
    rows = rng.choice(len(frame), size=int(round(len(frame) * share)), replace=False)
    for position in rows:
        text = str(result.iloc[position][TEXT])
        cut = text[: max(10, int(len(text) * rng.uniform(*keep)))]
        result.iloc[position, result.columns.get_loc(TEXT)] = cut.rsplit(" ", 1)[0] if " " in cut else cut
    return result


def inject_new_vocabulary(frame: pd.DataFrame, share: float, rng: np.random.Generator) -> pd.DataFrame:
    """Appends a sentence about a product the model never saw to a fraction of the tickets."""
    result = frame.copy()
    rows = rng.choice(len(frame), size=int(round(len(frame) * share)), replace=False)
    for position in rows:
        sentence = NEW_PRODUCT_SENTENCES[int(rng.integers(len(NEW_PRODUCT_SENTENCES)))]
        result.iloc[position, result.columns.get_loc(TEXT)] = f"{result.iloc[position][TEXT]} {sentence}"
    return result


def add_noise(text: str, rng: np.random.Generator, typo_rate: float, junk_rate: float, upper_rate: float) -> str:
    """Typos (delete / duplicate / swap neighbours), random capitalised words and garbage characters."""
    words = []
    for word in str(text).split(" "):
        if rng.random() < upper_rate:
            word = word.upper() if rng.random() < 0.5 else word.swapcase()
        words.append(word)
    chars = list(" ".join(words))
    out: list[str] = []
    i = 0
    while i < len(chars):
        char = chars[i]
        roll = rng.random()
        if char.isalpha() and roll < typo_rate:
            kind = int(rng.integers(3))
            if kind == 0:  # drop
                pass
            elif kind == 1:  # duplicate
                out.extend([char, char])
            elif i + 1 < len(chars):  # swap with the next character
                out.extend([chars[i + 1], char])
                i += 1
            else:
                out.append(char)
        else:
            out.append(char)
        if rng.random() < junk_rate:
            out.append(JUNK_CHARACTERS[int(rng.integers(len(JUNK_CHARACTERS)))])
        i += 1
    return "".join(out)


def noisy_texts(frame: pd.DataFrame, config: DegradationConfig, rng: np.random.Generator) -> pd.DataFrame:
    result = frame.copy()
    rows = rng.choice(len(frame), size=int(round(len(frame) * config.noise_share)), replace=False)
    column = result.columns.get_loc(TEXT)
    for position in rows:
        result.iloc[position, column] = add_noise(
            result.iloc[position][TEXT], rng, config.typo_rate, config.junk_rate, config.upper_rate
        )
    return result


def degrade(
    frame: pd.DataFrame,
    foreign_pool: pd.DataFrame,
    seed: int,
    config: DegradationConfig | None = None,
    only: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Applies the degradations in a fixed order and returns (degraded frame, what was applied).

    `frame` and `foreign_pool` need the columns `text` and `label`. `only` restricts to some steps by name
    (surge, foreign, truncate, new_vocab, noise), used to show the effect of each one alone.
    """
    config = config or DegradationConfig()
    rng = np.random.default_rng(seed)
    steps = {
        "surge": lambda f: shift_label_distribution(f, config.surge_label, config.surge_share, rng),
        "foreign": lambda f: replace_with_foreign(f, foreign_pool, config.foreign_share, rng),
        "truncate": lambda f: truncate_texts(f, config.truncate_share, config.truncate_keep, rng),
        "new_vocab": lambda f: inject_new_vocabulary(f, config.new_vocab_share, rng),
        "noise": lambda f: noisy_texts(f, config, rng),
    }
    result = frame[[TEXT, LABEL]].reset_index(drop=True)
    applied: list[str] = []
    for name, step in steps.items():
        if only is not None and name not in only:
            continue
        result = step(result)
        applied.append(name)
    result[CLEAN] = result[TEXT].map(clean_text)
    return result, applied
