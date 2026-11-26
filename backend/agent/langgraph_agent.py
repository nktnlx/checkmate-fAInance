import uuid

from agent.interfaces import Tools
from core.llm import LLM
from core.settings import Settings
from orchestrator.interfaces import Agent, ChatResult


class LangGraphAgent(Agent):
    """Цикл агента: LLM выбирает тул → tool-node вызывает Tools → LLM формулирует ответ.

    В проде граф строится на LangGraph (llm-node → tool-node), узлы с тулами вызывают
    interrupt() и состояние хранится чекпоинтером (MemorySaver/SqliteSaver для MVP)
    под thread_id — см. docs/conventions.md «Доступ агента к IndexedDB».
    """

    def __init__(self, tools: Tools, llm: LLM, settings: Settings):
        self._tools = tools
        self._llm = llm
        self._settings = settings

    async def ask(
        self, question: str, thread_id: str | None = None, tool_result: dict | None = None
    ) -> ChatResult:
        thread_id = thread_id or str(uuid.uuid4())

        # TODO: если tool_result передан — резюмировать граф (Command(resume=tool_result))
        # TODO: иначе — стартовать граф заново (thread_id новый или существующий)
        # TODO: внутри графа — LLM выбирает тул (self._llm.complete(...)), затем
        #       tool-node дёргает self._tools.get_summary/get_labeled(...)
        # TODO: ограничить число раундов self._settings.max_tool_calls

        return ChatResult(
            status="done",
            thread_id=thread_id,
            answer="mock-answer",
        )
