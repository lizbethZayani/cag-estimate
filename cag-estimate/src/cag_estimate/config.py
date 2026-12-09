from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings

DEFAULT_SESSION_MAX_TURNS = 6
DEFAULT_SESSION_MAX_SESSIONS = 1000
DEFAULT_STRUCTURED_MAX_TOKENS = 8192


class Settings(BaseSettings):
    anthropic_api_key: str
    openai_api_key: str | None = None
    llm_provider: str = "anthropic"
    llm_model: str = "claude-haiku-4-5-20251001"
    fallback_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 60
    llm_num_retries: int = 2
    # Output budget for structured (Instructor) calls; too low truncates large estimates.
    llm_structured_max_tokens: int = DEFAULT_STRUCTURED_MAX_TOKENS
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 86400
    embedding_model: str = "text-embedding-3-small"
    # Needed only for embedding models missing from the built-in dimensions map.
    embedding_dims: int | None = None
    # Single default for the semantic cache: cosine similarity needed to reuse an answer.
    semantic_cache_threshold: float = 0.90
    semantic_cache_ttl: int = 86400
    # Log would-be hits without serving them (to calibrate the threshold).
    semantic_cache_log_only: bool = False
    semantic_cache_enabled: bool = True
    # Sliding window: one turn = one user + one assistant message.
    session_max_turns: int = DEFAULT_SESSION_MAX_TURNS
    # Safety cap for the in-memory session store (LRU eviction beyond it).
    session_max_sessions: int = DEFAULT_SESSION_MAX_SESSIONS
    # Seconds of inactivity after which a session expires; 0 disables expiry.
    session_idle_ttl_seconds: int = 0
    # Compress evicted history: pin anchor turns and summarize the rest (False = plain drop).
    session_compression_enabled: bool = True
    # Most anchor (hard-constraint) turns pinned per session; older ones fold into the summary.
    session_max_anchors: int = 5
    # Longest cumulative summary of evicted turns, in characters.
    session_summary_max_chars: int = 2000
    # "llm" folds evicted turns with one short LLM call (extractive fallback on failure).
    session_summary_mode: Literal["llm", "extractive"] = "llm"
    # Model for those calls (use a cheap one); None = the router's primary model.
    session_summary_model: str | None = None
    # Attachment limits: file count, bytes per file, chars of transcript + attachments.
    attachment_max_files: int = 5
    attachment_max_bytes: int = 5_000_000
    attachment_max_chars_total: int = 80_000
    # Longest transcript accepted by the session estimate endpoint, in characters.
    transcript_max_chars: int = 80_000
    # Reviewed estimates: actor drafts, critic audits, boss decides. 2 = one draft plus one
    # directed retry (worst case 2 actor + 2 critic calls).
    acb_max_iterations: int = 2
    # Model for the critic calls (use a cheap one); None = the router's primary model.
    critic_model: str | None = None
    # SQLAlchemy async URL (env DATABASE_URL), e.g. postgresql+asyncpg://user:pass@host:5432/db
    database_url: str | None = None
    # Default retrieval strategy of /search: dense vectors only or vectors + full text (RRF).
    search_mode: Literal["vector", "hybrid"] = "vector"
    # Rerank the recalled candidates with a cross-encoder (loaded lazily on first use).
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Reciprocal Rank Fusion smoothing constant.
    rrf_k: int = 60
    # Candidates retrieved before reranking; the final size is the request k.
    recall_k: int = 50
    # OpenAI model used with the Responses API to generate cited RAG estimates.
    generation_model: str = "gpt-4o-mini"
    # Retrieved chunks passed to the generator as context.
    rag_top_k: int = 10
    generation_max_output_tokens: int = 4000
    # Tool-using estimation agent (hand-written loop over the Responses API).
    agent_model: str = "gpt-5"
    agent_reasoning_effort: str = "medium"
    # Maximum model turns before the agent run is aborted.
    agent_max_iterations: int = 10
    agent_max_output_tokens: int = 16000
    # LangGraph estimation flow: OpenAI model for the node calls and their output budget.
    graph_model: str = "gpt-4o-mini"
    graph_max_output_tokens: int = 4000
    # Multi-agent graph: estimates below this confidence pause for a human decision.
    human_review_confidence_threshold: float = 0.6
    multiagent_max_steps: int = 8
    # Logfire write token; None disables the export (spans become no-ops).
    logfire_token: str | None = None
    app_env: str = "development"
    log_level: str = "DEBUG"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    """Get and cache settings instance."""
    return Settings()
