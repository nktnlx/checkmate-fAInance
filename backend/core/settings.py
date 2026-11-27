from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Поля сопоставляются с переменными окружения по имени в верхнем регистре
    (pydantic-settings), без ручного os.environ.get на каждое поле.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "https://mock-llm-provider.example/v1"
    llm_api_key: str = "mock-api-key"
    llm_model: str = "mock-model"
    llm_requests_per_minute: float = 18
    max_tool_calls: int = 5
    thread_ttl_seconds: int = 300
    checkpointer_path: str = "mock-checkpointer.db"
    log_level: str = "INFO"
