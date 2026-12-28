from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Fields map to uppercase env vars automatically; llm_base_url/llm_api_key/llm_model are required, so a missing provider fails fast instead of running on mock values."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    judge_llm_base_url: str | None = None
    judge_llm_api_key: str | None = None
    judge_llm_model: str | None = None
    llm_requests_per_minute: float = 18
    llm_max_retries: int = 5
    max_tool_calls: int = 10
    thread_ttl_seconds: int = 1800
    redis_url: str = "redis://redis:6379"
    log_level: str = "INFO"
