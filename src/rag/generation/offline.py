"""Offline stand-in for the LLM (LLM_PROVIDER=offline): extractive, no network, no key.

It is NOT a language model: it reads the excerpts and the question from the prompt and returns the sentences (or
table rows) of the excerpts that best match the question, copied word for word, each group with its page citation
(src/rag/generation/extractive.py). With embeddings the sentences are ranked by meaning plus shared words; without
them, by shared words only. It exists to run and demonstrate /chat end to end (and its guardrails) without an API
key: answers are copied text, never generated explanations, and it cannot combine facts or rephrase.
"""

from typing import Any

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from src.rag.generation.extractive import (
    MAX_UNITS,
    SCORE_MARGIN,
    compose_answer,
    parse_prompt,
    rank_units,
    select_units,
)
from src.rag.generation.prompt import NOT_FOUND_ANSWER


class ExtractiveDemoChatModel(BaseChatModel):
    max_units: int = MAX_UNITS
    margin: float = SCORE_MARGIN
    embeddings: Any = None  # a LangChain Embeddings (e.g. the index's); None → ranking by shared words only
    _vectors: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "extractive-demo"

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        """Unit vectors are cached by text: the same manual sentences come back on every request."""
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if missing:
            vectors = np.array(self.embeddings.embed_documents(missing), dtype=float).reshape(len(missing), -1)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
            self._vectors.update(zip(missing, vectors, strict=True))
        return np.array([self._vectors[text] for text in texts])

    def _embed_query(self, text: str) -> np.ndarray:
        vector = np.array(self.embeddings.embed_query(text), dtype=float)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        excerpts, question = parse_prompt(str(messages[-1].content))
        embedded = self.embeddings is not None
        ranked = rank_units(
            question,
            excerpts,
            self._embed_query if embedded else None,
            self._embed_documents if embedded else None,
        )
        selected = select_units(ranked, self.max_units, self.margin)
        text = compose_answer(selected) if selected else NOT_FOUND_ANSWER
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
