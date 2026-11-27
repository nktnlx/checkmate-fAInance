from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Поля сопоставляются с переменными окружения по имени в верхнем регистре
    (pydantic-settings), без ручного os.environ.get на каждое поле.

    llm_base_url/llm_api_key/llm_model обязательны — без реального провайдера
    (см. backend/.env.example) приложение вообще не стартует, а не работает на
    моковых значениях: pydantic при отсутствии хотя бы одной из них кидает
    ValidationError со списком всех отсутствующих полей.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_requests_per_minute: float = 18
    max_tool_calls: int = 5
    thread_ttl_seconds: int = 300
    checkpointer_path: str = "mock-checkpointer.db"
    log_level: str = "INFO"
