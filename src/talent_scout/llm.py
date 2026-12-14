"""LLM factory and resilient structured-output invocation helpers."""

from __future__ import annotations

from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from talent_scout.config import get_settings

T = TypeVar("T", bound=BaseModel)


def get_chat_model(temperature: float = 0.0) -> BaseChatModel:
    """Instantiate the configured LangChain chat model (Gemini preferred)."""
    settings = get_settings()
    provider = settings.llm_provider

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.effective_gemini_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to your .env file."
            )
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.effective_gemini_key,
            temperature=temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def invoke_structured_with_retry(
    llm: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage],
    max_retries: int = 2,
) -> T:
    """Invoke LLM with Pydantic structured output, retrying on malformed output."""
    structured_llm = llm.with_structured_output(schema)
    last_exc: Exception | None = None
    attempt_messages = list(messages)

    for attempt in range(max_retries + 1):
        try:
            result = structured_llm.invoke(attempt_messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                attempt_messages = list(messages) + [
                    HumanMessage(
                        content=(
                            f"Your previous response failed schema validation ({exc}). "
                            f"Return ONLY valid output matching {schema.__name__}."
                        )
                    )
                ]

    raise RuntimeError(
        f"Structured output for {schema.__name__} failed after {max_retries + 1} attempts: {last_exc}"
    )
