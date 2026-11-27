import uuid
from pathlib import Path

from agent.interfaces import Tools
from core.llm import LLM
from core.prompts import PromptReader
from core.settings import Settings
from orchestrator.interfaces import Agent, ChatResult

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"


class LangGraphAgent(Agent):
    """Цикл агента: LLM выбирает тул → tool-node вызывает Tools → LLM формулирует ответ.

    В проде граф строится на LangGraph (llm-node → tool-node), узлы с тулами вызывают
    interrupt() и состояние хранится чекпоинтером (MemorySaver/SqliteSaver для MVP)
    под thread_id — см. docs/conventions.md «Доступ агента к IndexedDB».
    """

    def __init__(self, tools: Tools, llm: LLM, settings: Settings, prompt_reader: PromptReader):
        self._tools = tools
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)

    async def ask(
        self, question: str, thread_id: str | None = None, tool_result: dict | None = None
    ) -> ChatResult:
        thread_id = thread_id or str(uuid.uuid4())

        # TODO: если tool_result передан — резюмировать граф (Command(resume=tool_result))
        # TODO: иначе — стартовать граф заново (thread_id новый или существующий), системное
        #       сообщение — {"role": "system", "content": self._system_prompt}
        # TODO: внутри графа — LLM выбирает тул (self._llm.complete(...)), затем
        #       tool-node дёргает self._tools.get_transactions/get_summary(...)
        # TODO: ограничить число раундов self._settings.max_tool_calls

        return ChatResult(
            status="done",
            thread_id=thread_id,
            answer="mock-answer",
        )
