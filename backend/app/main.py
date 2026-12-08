import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from agent.langgraph_agent import LangGraphAgent
from analytics.index_analytics import IndexAnalytics
from app.routes import chat, statements
from core.llm import OpenAiCompatibleLLM
from core.prompts import PromptReader
from core.settings import Settings
from ingestion.statement_parsing import StatementError
from ingestion.workflow_ingestion import WorkflowIngestion
from orchestrator.orchestrator import Orchestrator


STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings()

    # Единственное место настройки логирования — дальше каждый модуль сам берёт
    # logging.getLogger(__name__), без инъекции через конструкторы.
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    llm = OpenAiCompatibleLLM(settings)
    prompt_reader = PromptReader()

    ingestion = WorkflowIngestion(llm, prompt_reader, settings)
    index_analytics = IndexAnalytics()

    # AsyncRedisSaver — чекпоинтер треда агента (многопользовательский бэкенд,
    # thread_id живёт скользящее окно TTL, а не вечно в памяти процесса — см.
    # agent/langgraph_agent.py и Settings.thread_ttl_seconds). Поднимается один
    # раз на весь процесс через FastAPI lifespan, а не на каждый запрос:
    # asetup() создаёт индексы RediSearch (нужны один раз при старте), а не на
    # каждый вызов агента. ttl.default_ttl — в МИНУТАХ (контракт библиотеки, не
    # секунды, как в settings.thread_ttl_seconds, отсюда /60), refresh_on_read
    # — чтение чекпоинта (ask() на существующий thread_id) тоже сдвигает TTL,
    # не только запись.
    ttl = {"default_ttl": settings.thread_ttl_seconds / 60, "refresh_on_read": True}
    async with AsyncRedisSaver.from_conn_string(settings.redis_url, ttl=ttl) as checkpointer:
        await checkpointer.asetup()

        agent = LangGraphAgent(
            tools=index_analytics,
            llm=llm,
            settings=settings,
            prompt_reader=prompt_reader,
            checkpointer=checkpointer,
        )

        app.state.orchestrator = Orchestrator(
            ingestion=ingestion,
            data_store=index_analytics,
            agent=agent,
        )

        yield


def create_app() -> FastAPI:
    app = FastAPI(title="checkmate-fAInance", lifespan=lifespan)

    @app.exception_handler(StatementError)
    async def invalid_statement(_request: Request, exc: StatementError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    app.include_router(statements.router)
    app.include_router(chat.router)

    if os.path.isdir(STATIC_DIR):
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


app = create_app()
