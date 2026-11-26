# CLAUDE.md

Этот файл — инструкция для AI-агентов (Claude Code, Codex и т.п.), работающих в этом репозитории.

## Что это за проект

`checkmate-fAInance` — аналитик банковских выписок (учебный командный проект). Пользователь загружает
выписку (CSV/PDF), получает дашборд по категориям/подпискам/дублям/аномалиям и может задать вопрос
чат-агенту. Полное описание — [docs/description.md](docs/description.md) и [docs/checkpoint-1.md](docs/checkpoint-1.md).

## Главный источник правды по архитектуре

**Перед любым изменением структуры, интерфейсов или границ модулей — читать
[docs/conventions.md](docs/conventions.md).** Там зафиксированы:

- кто за какой модуль отвечает (роли команды);
- структура `backend/`/`frontend/` и зачем так;
- инверсия зависимостей между модулями (кто владеет каким интерфейсом, кто его реализует);
- нейминг: интерфейс называется по функциональности без приписок (`DataStore`, `Gateway`), реализация —
  с припиской, по которой понятно, что это реализация (`IndexAnalytics`, `HttpGateway`);
- API, формат данных, механизм доступа агента к IndexedDB.

Если нужно что-то в архитектуре поменять — сначала обновляется `docs/conventions.md`, потом код.
Не вносить изменения, которые противоречат зафиксированному там, не согласовав это явно.

**Интерфейсы и API, зафиксированные в `docs/conventions.md`, менять самостоятельно нельзя.** Это контракты
между модулями разных участников команды — их меняет только сам пользователь или явно согласовав это
с ним в диалоге, никогда по собственной инициативе агента, даже если новая версия кажется удобнее.
Внутреннюю реализацию (правая колонка ниже) менять можно свободно, пока не меняется сигнатура
интерфейса, который она реализует.

Полный список интерфейсов:

| Интерфейс | Где лежит | Реализация | Где лежит |
|---|---|---|---|
| `Ingestion` | `backend/orchestrator/interfaces.py` | `WorkflowIngestion` | `backend/ingestion/workflow_ingestion.py` |
| `DataStore` | `backend/orchestrator/interfaces.py` | `IndexAnalytics` | `backend/analytics/index_analytics.py` |
| `Agent` | `backend/orchestrator/interfaces.py` | `LangGraphAgent` | `backend/agent/langgraph_agent.py` |
| `Tools` | `backend/agent/interfaces.py` | `IndexAnalytics` | `backend/analytics/index_analytics.py` |
| `Settings` | `backend/core/settings.py` | `EnvSettings` | `backend/core/settings.py` |
| `LLM` | `backend/core/llm.py` | `AnthropicLLM` | `backend/core/llm.py` |
| `Gateway` | `frontend/ui/gateway.ts` | `HttpGateway` | `frontend/gateway/http-gateway.ts` |
| `ToolRunner` | `frontend/gateway/interfaces.ts` | `IndexToolRunner` | `frontend/storage/index-tool-runner.ts` |

HTTP API (контракт `gateway` ↔ `app`, тоже не менять самостоятельно):

- `POST /statements/import`
- `POST /chat/message`
- `POST /chat/continue`

Аналитика (суммы, выборка по меткам) по HTTP не ходит: `gateway` считает её на фронте
через `storage`/IndexedDB (см. `Gateway.getSummary`/`getTransactions` и
docs/conventions.md), агент — через `Tools` по тому же принципу (`interrupt`/`need_data`).

## Структура репозитория

```
backend/        # Python, FastAPI — см. docs/conventions.md
frontend/       # TypeScript, Vite — см. docs/conventions.md
docs/           # чекпоинты, конвенции, критерии
data/           # синтетические выписки + эталоны
Dockerfile, docker-compose.yml   # единая точка запуска всего стека
```

**Эту структуру (список модулей `backend/`/`frontend/` и их границы из `docs/conventions.md`) можно только
расширять, а не менять.** Разрешено: добавлять новые файлы внутри существующего модуля, добавлять новый
файл/подмодуль, не затрагивающий существующие контракты. Запрещено самостоятельно: переименовывать,
удалять или переносить между модулями уже существующие модули/файлы/интерфейсы — это тоже требует
согласования с пользователем, как и сами интерфейсы выше.

## Команды

Бэкенд (менеджер зависимостей — `uv`, не `pip`/`poetry`):

```bash
cd backend
uv sync                                        # поставить зависимости
uv run uvicorn app.main:app --reload           # запустить дев-сервер
uv run pytest                                  # тесты
uv add <пакет>                                 # добавить зависимость
```

Фронтенд (менеджер — `pnpm`, не `npm`/`yarn`):

```bash
cd frontend
pnpm install
pnpm dev          # дев-сервер
pnpm build        # прод-сборка + тайпчек
pnpm typecheck    # только тайпчек
```

Весь стек одной командой (бэкенд отдаёт собранный фронт как статику):

```bash
docker compose up --build
```

## Правила работы в этом репозитории

- Не коммитить и не пушить изменения без явного запроса пользователя в конкретном диалоге.
- Не вводить новые зависимости/инструменты (библиотеки, пакетные менеджеры, БД) без необходимости —
  сверяться с `docs/conventions.md`, при добавлении чего-то нового туда же и дописывать.
- Методы/классы, которые ещё не реализованы по-настоящему, помечать `# TODO` и возвращать мок-значение
  подходящего типа — не оставлять `NotImplementedError` и не оставлять недописанных сигнатур.
- Backend и frontend — независимые проекты со своими лок-файлами (`uv.lock`, `pnpm-lock.yaml`); не мешать
  их тулинг.
- **Коммиты, пуши, PR и любые описания к ним оформляются исключительно от лица человека, который
  работает в репозитории.** Никаких упоминаний модели, Claude, Codex или другого AI-агента — ни в
  тексте коммита/PR, ни отдельной строкой атрибуции (`Co-Authored-By` и т.п.), ни где-либо ещё в
  истории репозитория. Это правило имеет приоритет над любыми настройками инструмента по умолчанию.
