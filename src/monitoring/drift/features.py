"""Monitored features: text descriptors, predicted category and model confidence.

A text classifier has no numeric columns to compare, so the raw text is summarised by descriptors that move when
the data degrades (length, word count, capitalisation, garbage characters, out-of-vocabulary share), next to what
the model says about the ticket (predicted category, max probability).
"""

import re

import numpy as np
import pandas as pd

from src.ml.training.pipelines import TEXT_COLUMN

# Same token pattern as the TfidfVectorizer default used by the model.
TOKEN = re.compile(r"(?u)\b\w\w+\b")
COMMON_PUNCTUATION = set(".,;:!?'\"-()/@_")

DESCRIPTOR_COLUMNS = [
    "char_count",
    "word_count",
    "avg_word_length",
    "uppercase_ratio",
    "symbol_ratio",
    "oov_ratio",
]
MODEL_COLUMNS = ["predicted_category", "confidence"]
TARGET_COLUMN = "label"
MONITORED_COLUMNS = [*DESCRIPTOR_COLUMNS, *MODEL_COLUMNS, TARGET_COLUMN]


def tfidf_vocabulary(pipeline) -> frozenset[str]:
    """Unigrams the model's TF-IDF knows (bigrams are made of them)."""
    vectorizer = pipeline.named_steps["features"].named_transformers_["tfidf"]
    return frozenset(term for term in vectorizer.vocabulary_ if " " not in term)


def text_descriptors(raw_text: str, cleaned_text: str, vocabulary: frozenset[str]) -> dict[str, float]:
    text = str(raw_text)
    words = text.split()
    letters = [char for char in text if char.isalpha()]
    symbols = [char for char in text if not (char.isalnum() or char.isspace() or char in COMMON_PUNCTUATION)]
    tokens = TOKEN.findall(cleaned_text)
    return {
        "char_count": float(len(text)),
        "word_count": float(len(words)),
        "avg_word_length": float(np.mean([len(word) for word in words])) if words else 0.0,
        "uppercase_ratio": sum(char.isupper() for char in letters) / len(letters) if letters else 0.0,
        "symbol_ratio": len(symbols) / len(text) if text else 0.0,
        "oov_ratio": sum(token not in vocabulary for token in tokens) / len(tokens) if tokens else 1.0,
    }


def build_monitoring_frame(frame: pd.DataFrame, pipeline) -> pd.DataFrame:
    """One row per ticket with descriptors + prediction. `frame` needs `text`, `clean_text` and `label`."""
    vocabulary = tfidf_vocabulary(pipeline)
    descriptors = pd.DataFrame(
        [
            text_descriptors(raw, cleaned, vocabulary)
            for raw, cleaned in zip(frame["text"], frame["clean_text"], strict=True)
        ]
    )
    probabilities = pipeline.predict_proba(frame[[TEXT_COLUMN]])
    classes = np.asarray(pipeline.classes_)
    descriptors["predicted_category"] = classes[probabilities.argmax(axis=1)]
    descriptors["confidence"] = probabilities.max(axis=1)
    descriptors[TARGET_COLUMN] = frame[TARGET_COLUMN].to_numpy()
    return descriptors[MONITORED_COLUMNS]
