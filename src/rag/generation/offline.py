"""Offline stand-in for the LLM (LLM_PROVIDER=offline): extractive, no network, no key.

It is NOT a language model: it reads the excerpts from the prompt and returns the first sentences of the best
excerpt with its page citation. It exists to run and demonstrate /chat end to end (and its guardrails) without an
API key; answers are copied text, not generated explanations.
"""

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_EXCERPT = re.compile(r"\[page (\d+)\] \([^)]*\)\n(.*?)(?=\n\n\[page \d+\]|\n\nQUESTION:|\Z)", re.DOTALL)


class ExtractiveDemoChatModel(BaseChatModel):
    max_sentences: int = 3

    @property
    def _llm_type(self) -> str:
        return "extractive-demo"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = str(messages[-1].content)
        match = _EXCERPT.search(prompt)
        if not match:
            text = "I could not find this information in the manual."
        else:
            page, excerpt = match.group(1), " ".join(match.group(2).split())
            sentences = re.split(r"(?<=[.!?])\s+", excerpt)
            text = f"{' '.join(sentences[: self.max_sentences])} [page {page}]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
