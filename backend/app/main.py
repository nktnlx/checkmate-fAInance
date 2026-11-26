import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agent.langgraph_agent import LangGraphAgent
from analytics.index_analytics import IndexAnalytics
from app.routes import analytics, chat, statements
from core.llm import AnthropicLLM
from core.settings import EnvSettings
from ingestion.workflow_ingestion import WorkflowIngestion
from orchestrator.orchestrator import Orchestrator

# Собранный фронтенд (pnpm build) кладётся сюда в Docker-образе — см. Dockerfile.
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


def create_app() -> FastAPI:
    app = FastAPI(title="checkmate-fAInance")

    settings = EnvSettings()
    llm = AnthropicLLM(settings)

    ingestion = WorkflowIngestion()
    index_analytics = IndexAnalytics()
    agent = LangGraphAgent(tools=index_analytics, llm=llm, settings=settings)

    app.state.orchestrator = Orchestrator(
        ingestion=ingestion,
        data_store=index_analytics,
        agent=agent,
    )

    app.include_router(statements.router)
    app.include_router(analytics.router)
    app.include_router(chat.router)

    # Монтируется последним: иначе перехватил бы /statements, /analytics, /chat.
    # В локальной разработке (фронтенд не собран) директории нет — просто не отдаём статику.
    if os.path.isdir(STATIC_DIR):
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


app = create_app()
