"""LLM factory: provider and model from environment variables. Without an API key there is no LLM (the /chat
technical path answers 503; triage keeps working)."""

import os

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import DEFAULT_LLM_MODELS, LLM_MODEL, LLM_PROVIDER, LLM_TEMPERATURE

KEY_VARIABLES = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "offline": None}


class LLMUnavailableError(RuntimeError):
    pass


def llm_from_env(provider: str = LLM_PROVIDER, model: str = LLM_MODEL, embeddings=None) -> BaseChatModel | None:
    if provider not in KEY_VARIABLES:
        raise ValueError(f"LLM_PROVIDER inválido: {provider!r}. Use 'gemini', 'openai' ou 'offline'.")
    if provider == "offline":
        from src.rag.generation.offline import ExtractiveDemoChatModel

        return ExtractiveDemoChatModel(embeddings=embeddings)
    if not os.getenv(KEY_VARIABLES[provider]):
        return None
    model = model or DEFAULT_LLM_MODELS[provider]
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=LLM_TEMPERATURE, max_retries=2, timeout=30)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, temperature=LLM_TEMPERATURE, max_retries=2, timeout=30)


def describe(provider: str = LLM_PROVIDER, model: str = LLM_MODEL) -> str:
    return f"{provider}:{model or DEFAULT_LLM_MODELS.get(provider, '?')}"
