import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agent.langgraph_agent import LangGraphAgent
from analytics.index_analytics import IndexAnalytics
from app.routes import chat, statements
from core.llm import OpenAiCompatibleLLM
from core.settings import Settings
from ingestion.workflow_ingestion import WorkflowIngestion
from orchestrator.orchestrator import Orchestrator


STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


def create_app() -> FastAPI:
    app = FastAPI(title="checkmate-fAInance")

    settings = Settings()
    llm = OpenAiCompatibleLLM(settings)

    ingestion = WorkflowIngestion()
    index_analytics = IndexAnalytics()
    agent = LangGraphAgent(tools=index_analytics, llm=llm, settings=settings)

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
