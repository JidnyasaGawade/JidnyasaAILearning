"""Provider factory: chat models and embeddings, selected by env var only.

    LLM_PROVIDER=openai | ollama          (+ optional LLM_FALLBACK_PROVIDER)
    EMBEDDING_PROVIDER=openai | huggingface

Resilience (Project 1 focus):
  * Connect and read timeouts are configured separately
    (HTTP_CONNECT_TIMEOUT_SECONDS / HTTP_READ_TIMEOUT_SECONDS) — a provider
    that is unreachable and one that is slow are different failures.
  * Model objects are built once and cached (lru_cache). Each one owns a
    pooled HTTP client, so connections are reused across requests instead of
    paying connection setup on every call.
  * Retries: the OpenAI SDK retries only transient failures (408/409/429/5xx,
    timeouts) with exponential backoff and jitter — the same classification as
    app/resilience/retry.py. HTTP_MAX_RETRIES caps it. A 400 or 401 is never
    retried: that is a bug or a bad key, not a fault.
  * Chat fallback: if LLM_FALLBACK_PROVIDER is set, a failed primary call is
    re-run on the secondary provider (LangChain's `with_fallbacks`).

Embeddings deliberately have NO runtime fallback. Vectors from two different
embedding models live in different spaces; mixing them in one index silently
ruins retrieval. Switching embedding provider is a config change plus a
re-embed, which app/ingestion/indexers.rebuild_index_from_registry does on the
next start (each provider/model gets its own Chroma collection).
"""

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.resilience.timeouts import TimeoutConfig

logger = logging.getLogger(__name__)

CHAT_PROVIDERS = {"openai", "ollama"}
EMBEDDING_PROVIDERS = {"openai", "huggingface"}


def _timeouts() -> TimeoutConfig:
    s = get_settings()
    return TimeoutConfig(
        connect_seconds=s.http_connect_timeout_seconds, read_seconds=s.http_read_timeout_seconds
    )


def openai_key_configured() -> bool:
    key = get_settings().openai_api_key
    return bool(key) and "changeme" not in key


def _require_openai_key() -> str:
    if not openai_key_configured():
        raise ProviderError(
            "OPENAI_API_KEY is not set (or is still the placeholder). Put a real key in .env, or switch "
            "to local models with LLM_PROVIDER=ollama / EMBEDDING_PROVIDER=huggingface."
        )
    return get_settings().openai_api_key


# --------------------------------------------------------------------------
# Chat models
# --------------------------------------------------------------------------
def chat_model_name(provider: str, purpose: str = "answer") -> str:
    s = get_settings()
    if provider == "openai":
        return s.openai_grader_model if purpose == "grader" else s.openai_chat_model
    if provider == "ollama":
        return (s.ollama_grader_model or s.ollama_chat_model) if purpose == "grader" else s.ollama_chat_model
    raise ProviderError(f"Unknown LLM provider '{provider}'. Expected one of {sorted(CHAT_PROVIDERS)}.")


@lru_cache
def _build_chat_model(provider: str, model: str) -> BaseChatModel:
    s = get_settings()
    timeout = _timeouts()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=_require_openai_key(),
            temperature=s.llm_temperature,
            timeout=timeout.as_httpx_timeout(),
            max_retries=s.http_max_retries,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=s.ollama_base_url,
            temperature=s.llm_temperature,
            client_kwargs={"timeout": timeout.as_httpx_timeout()},
        )
    raise ProviderError(f"Unknown LLM provider '{provider}'. Expected one of {sorted(CHAT_PROVIDERS)}.")


def _providers_in_order() -> list[str]:
    s = get_settings()
    providers = [s.llm_provider]
    if s.llm_fallback_provider and s.llm_fallback_provider != s.llm_provider:
        providers.append(s.llm_fallback_provider)
    return providers


def _with_fallbacks(builders: list) -> Runnable:
    """Builds every configured provider; a provider that can't even be
    constructed (e.g. missing key) is skipped so the fallback still works.
    """
    runnables, errors = [], []
    for build in builders:
        try:
            runnables.append(build())
        except ProviderError as exc:
            errors.append(str(exc))
    if not runnables:
        raise ProviderError("; ".join(errors))
    if errors:
        logger.warning("chat provider skipped: %s", "; ".join(errors))
    primary, *fallbacks = runnables
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def get_chat_model(purpose: str = "answer") -> Runnable:
    """purpose: 'answer' (route/rewrite/generate) or 'grader' (cheap model)."""
    return _with_fallbacks(
        [lambda p=p: _build_chat_model(p, chat_model_name(p, purpose)) for p in _providers_in_order()]
    )


def get_structured_model(schema: type, purpose: str = "answer") -> Runnable:
    """A chat model constrained to return an instance of `schema` (Pydantic)."""
    return _with_fallbacks(
        [
            lambda p=p: _build_chat_model(p, chat_model_name(p, purpose)).with_structured_output(schema)
            for p in _providers_in_order()
        ]
    )


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------
def embedding_model_name() -> str:
    s = get_settings()
    if s.embedding_provider == "openai":
        return s.openai_embedding_model
    if s.embedding_provider == "huggingface":
        return s.huggingface_embedding_model
    raise ProviderError(
        f"Unknown EMBEDDING_PROVIDER '{s.embedding_provider}'. Expected one of {sorted(EMBEDDING_PROVIDERS)}."
    )


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    model = embedding_model_name()
    if s.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=model,
            api_key=_require_openai_key(),
            timeout=_timeouts().as_httpx_timeout(),
            max_retries=s.http_max_retries,
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    # Runs locally on CPU; the model downloads once into the HF cache volume.
    return HuggingFaceEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})
