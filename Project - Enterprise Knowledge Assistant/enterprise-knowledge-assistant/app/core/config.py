"""Central configuration via Pydantic Settings.

All secrets and provider choices come from the environment (.env locally,
GitHub Secrets -> container env in CI/CD). Switching LLM, embedding or
retrieval provider must never require a code change — only an env var.
"""

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- App ---
    app_env: str = "development"
    log_level: str = "INFO"
    secret_key: str = "changeme"

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- Auth ---
    jwt_secret_key: str = "changeme"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    # Seeded demo user. This is a teaching project, not an identity system:
    # one user from env vars is enough to show token issue / verify / expiry.
    demo_username: str = "demo"
    demo_password: str = "demo-password"

    # --- Postgres ---
    database_url: str = "postgresql://kb_user:changeme@localhost:5432/knowledge_assistant"

    # --- LLM ---
    llm_provider: str = "openai"  # openai | ollama
    llm_fallback_provider: str = ""  # "" (none) | ollama | openai
    llm_temperature: float = 0.0
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_grader_model: str = "gpt-4o-mini"  # the cheap model used by the grade node
    ollama_base_url: str = "http://ollama:11434"
    ollama_chat_model: str = "llama3.1"
    ollama_grader_model: str = ""  # empty = same as ollama_chat_model

    # Cost per 1M tokens, [input, output], keyed by model name. Prices change:
    # verify them on the day you record / report numbers. Local models cost 0.
    llm_prices_per_1m: dict[str, list[float]] = {
        "gpt-4o-mini": [0.15, 0.60],
        "gpt-4.1-mini": [0.40, 1.60],
        "gpt-4.1-nano": [0.10, 0.40],
    }

    # --- Embeddings ---
    embedding_provider: str = "openai"  # openai | huggingface
    openai_embedding_model: str = "text-embedding-3-small"
    huggingface_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Ingestion ---
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_upload_mb: int = 20

    # --- Vector store ---
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "enterprise_knowledge"

    # --- Retrieval ---
    retrieval_mode: str = "hybrid+rerank"  # vector | hybrid | hybrid+rerank
    retrieval_top_k: int = 5  # chunks handed to the LLM
    retrieval_fetch_k: int = 20  # candidates per retriever before fusion / rerank
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_warmup: bool = True  # load the cross-encoder in the background at startup

    # --- Agent ---
    max_retrieval_attempts: int = 3
    langgraph_recursion_limit: int = 25
    agent_max_context_chunks: int = 8

    # --- Guardrails ---
    max_question_chars: int = 1000
    grounding_min_support: float = 0.6

    # --- Evaluation ---
    eval_judge_model: str = ""  # Ragas judge (same provider as LLM_PROVIDER); empty = the chat model

    # --- Observability ---
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "enterprise-knowledge-assistant"

    # --- Resilience ---
    http_connect_timeout_seconds: float = 5.0
    http_read_timeout_seconds: float = 30.0
    http_max_retries: int = 3
    http_max_concurrency: int = 10

    # --- UI ---
    api_base_url: str = "http://api:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_tracing(settings: Settings) -> None:
    """LangSmith reads its config from os.environ, not from our Settings
    object. Docker Compose already exports .env into the container; this
    covers running outside Docker (e.g. `uvicorn` from a venv).
    """
    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.langchain_api_key)
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langchain_project)
