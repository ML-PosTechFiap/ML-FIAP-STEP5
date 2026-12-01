"""Test doubles: no network, no API key, no model download."""

import math
import re
import zlib

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.ml.prediction.predictor import Prediction


class BagOfWordsEmbeddings(Embeddings):
    """Hashed bag of words, L2-normalized: texts sharing words are similar, which is enough to test retrieval."""

    def __init__(self, dimensions: int = 512):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]{3,}", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class RecordingChatModel(BaseChatModel):
    """Fake LLM: returns the scripted answers in order and records every prompt it received."""

    answers: list[str]
    prompts: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.prompts.append("\n".join(str(message.content) for message in messages))
        answer = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


class StubPredictor:
    """Triage stub: always the given category, and records the texts it classified."""

    def __init__(self, category: str, confidence: float = 0.8, alternatives: list[tuple[str, float]] | None = None):
        self.category, self.confidence, self.texts = category, confidence, []
        self.alternatives = alternatives or []
        self.metadata = {"model_name": "stub"}

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        self.texts.append(text)
        return Prediction(self.category, self.confidence, list(self.alternatives))
