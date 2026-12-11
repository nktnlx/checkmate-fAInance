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
    # LLM-судья eval-пайплайна (tests/eval): желательно модель другого семейства, чем у
    # агента, чтобы судья не оценивал «свои» ответы. Приложением не используются.
    judge_llm_base_url: str | None = None
    judge_llm_api_key: str | None = None
    judge_llm_model: str | None = None
    llm_requests_per_minute: float = 18
    # Повторы запроса к провайдеру при обрыве соединения, таймауте, 429 и 5xx — со
    # встроенным в openai SDK экспоненциальным backoff (0.5 → 8 с). Обрывы
    # соединения у провайдера случаются и на длинных прогонах (eval, импорт), поэтому
    # SDK-дефолт в 2 повтора мал. Повторы идут внутри одного вызова LLM, а значит
    # не расходуют бюджет тулов агента (max_tool_calls).
    llm_max_retries: int = 5
    max_tool_calls: int = 5
    # Скользящее окно неактивности треда агента (AsyncRedisSaver, см.
    # agent/langgraph_agent.py): обновляется при каждом сообщении, не жёсткий
    # лимит на разговор целиком. 30 минут — запас на паузу/чтение ответа между
    # сообщениями (LLM-вызов сам по себе может занимать 30-50+ секунд), а не
    # просто подгон под редкую активность.
    thread_ttl_seconds: int = 1800
    redis_url: str = "redis://redis:6379"
    log_level: str = "INFO"
