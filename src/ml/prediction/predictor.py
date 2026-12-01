"""Inference for the triage model: same cleaning as training, category plus confidence."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from src.ml.preprocessing.text import clean_text
from src.ml.training.pipelines import TEXT_COLUMN


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    alternatives: list[tuple[str, float]]


class TriagePredictor:
    """Wraps the exported scikit-learn pipeline (models/trained) and its metadata."""

    def __init__(self, pipeline, metadata: dict | None = None):
        self.pipeline = pipeline
        self.metadata = metadata or {}
        self.labels: list[str] = [str(label) for label in pipeline.classes_]

    @classmethod
    def load(cls, model_path: Path) -> "TriagePredictor":
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {model_path}. Treine antes: uv run python -m src.ml.training.train"
            )
        metadata_path = model_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        return cls(joblib.load(model_path), metadata)

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        frame = pd.DataFrame({TEXT_COLUMN: [clean_text(text)]})
        probabilities = self.pipeline.predict_proba(frame)[0]
        ranked = sorted(zip(self.labels, probabilities, strict=True), key=lambda item: item[1], reverse=True)
        best_label, best_probability = ranked[0]
        return Prediction(
            category=best_label,
            confidence=float(best_probability),
            alternatives=[(label, float(probability)) for label, probability in ranked[1:top_k]],
        )
