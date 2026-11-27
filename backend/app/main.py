import logging
import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agent.langgraph_agent import LangGraphAgent
from analytics.index_analytics import IndexAnalytics
from app.routes import chat, statements
from core.llm import OpenAiCompatibleLLM
from core.prompts import PromptReader
from core.settings import Settings
from ingestion.workflow_ingestion import WorkflowIngestion
from orchestrator.orchestrator import Orchestrator


STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


def create_app() -> FastAPI:
    app = FastAPI(title="checkmate-fAInance")

    settings = Settings()

    # Единственное место настройки логирования — дальше каждый модуль сам берёт
    # logging.getLogger(__name__), без инъекции через конструкторы.
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    llm = OpenAiCompatibleLLM(settings)
    prompt_reader = PromptReader()

    ingestion = WorkflowIngestion(llm, prompt_reader, settings)
    index_analytics = IndexAnalytics()
    agent = LangGraphAgent(tools=index_analytics, llm=llm, settings=settings, prompt_reader=prompt_reader)

    app.state.orchestrator = Orchestrator(
        ingestion=ingestion,
        data_store=index_analytics,
        agent=agent,
    )

    app.include_router(statements.router)
    app.include_router(chat.router)

    if os.path.isdir(STATIC_DIR):
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


app = create_app()
