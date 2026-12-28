# Конвенции проекта

Договорённости команды по структуре и API. Дополняются по ходу работы.

## Роли и зоны ответственности

- **Бортников Даниил**: A (данные) и B (воркфлоу импорта). Разбор выписки, категоризация, метки (подписки/регулярные/дубли/аномалии).
- **Козлов Никита**: C (модуль данных), D (агент и чат) и E (интеграция). Агрегации, выборка по меткам, тулы, чат-агент, сборка, CI, на фронте `storage` и `gateway` (см. структуру ниже).
- **Никитин Александр**: F (защита) и G (UI). Дашборд, чат UI, питч.

## Структура проекта

```
checkmate-fAInance/
├── backend/
│   ├── orchestrator/  # Никита: координирует импорт/аналитику/чат, владеет интерфейсами (см. ниже)
│   ├── ingestion/     # Даниил: разбор CSV/PDF, категоризация, метки; в statement_samples/ синтетические выписки + эталоны
│   ├── analytics/     # Никита: агрегации, выборка по меткам, тулы для агента
│   ├── agent/          # Никита: чат-агент поверх тулов analytics
│   ├── app/            # composition root + точка входа + тонкий слой роутов (см. ниже)
│   ├── core/           # Settings, LLM (инкапсулирует rate-limit + логирование), общие модели в schemas.py (см. ниже)
│   └── tests/          # юнит/интеграционные тесты; eval-пайплайны в tests/eval/ (в CI не входят, запуск вручную)
├── frontend/
│   ├── main.ts         # composition root фронта, собирает storage → gateway → ui (см. ниже)
│   ├── ui/             # Александр: дашборд, чат UI, владеет интерфейсом Gateway (см. ниже)
│   ├── gateway/        # Никита: HttpGateway реализует Gateway, владеет ToolRunner, весь HTTP и протокол чата
│   └── storage/        # Никита: реализует ToolRunner, единственный модуль, который трогает IndexedDB
├── deploy/             # прод: compose-файл, Caddy (HTTPS) и разовая подготовка сервера
├── .github/workflows/  # CI/CD: тесты на PR, тесты и деплой при пуше в main
└── docs/               # чекпоинты, архитектура, конвенции
```

На бэке **ingestion** ведёт Даниил, **analytics + agent** ведёт Никита, координирует их **orchestrator**. Граница между ними состоит из двух контрактов:

- формат нормализованной операции с проставленными метками (ingestion → analytics);
- набор тул-обёрток, который analytics отдаёт агенту (analytics → agent). Никита должен уметь мокать его для eval агента независимо от реализации Даниила.

## Инверсия зависимостей между модулями

`orchestrator` содержит бизнес-логику. Ему нужно разобрать выписку, записать результат и ответить в чате, поэтому он сам описывает интерфейсы (ABC) для этого. Отдельного пакета вроде `ports` нет.

Интерфейс называется по функциональности, без приписок вроде «Port»: `Ingestion`, `DataStore`, `Agent`. У реализации приписка есть, чтобы было видно, что это реализация:

- `WorkflowIngestion` (в `ingestion`) реализует `Ingestion`;
- `LangGraphAgent` (в `agent`) реализует `Agent`;
- `IndexAnalytics` (в `analytics`) реализует `DataStore`.

Зависимость идёт от реализации к бизнес-модулю (DIP: интерфейс живёт у потребителя).

У `analytics` есть второй потребитель, `agent`. Он вызывает аналитические функции как LangGraph-тулы напрямую, минуя `orchestrator`. Для этого `agent` владеет интерфейсом `Tools` (`get_transactions`, `get_summary`), и его реализует та же `IndexAnalytics`. Отсюда зависимость `analytics → agent`.

Оба метода принимают один `TransactionFilter` (`label`/`category`/`status`/`statuses`/`direction`/`merchant`/`date_from`/`date_to`/`order_by`/`order_dir`/`limit`, все поля необязательны). `get_summary` принимает ещё и `SummaryQuery` (`group_by`: category/month/merchant/label/none, `metric`: sum/count). Фильтр повторяет фронтовый `TransactionFilter` (`frontend/ui/gateway.ts`). Отдельного `get_labeled` нет: для выборки по метке вызывают `get_transactions` с заполненным `label`.

`DataStore` и `Tools` специально не объединены, хотя их реализует один класс `IndexAnalytics` (Interface Segregation). `orchestrator` только пишет импортированные операции, поэтому `DataStore` объявляет только `save`. `agent` только читает, поэтому `Tools` объявляет только `get_transactions`/`get_summary`. Общий интерфейс заставил бы обоих зависеть от чужих методов. Сумм и выборки по меткам для дашборда (REST `/analytics/*`) в `DataStore` нет, их считает фронтенд (`gateway`/`storage` над IndexedDB, см. «Инверсия зависимостей на фронтенде» и «API» ниже).

От `core` модули `ingestion`/`analytics`/`agent`/`orchestrator`/`app` зависят напрямую, как от обычной библиотеки. Внутри `core` интерфейс есть только у `LLM`, на случай смены провайдера. `Settings` остаётся конкретным классом: менять источник настроек (переменные окружения) пока не планируется, см. «Модуль core» ниже.

`app` служит composition root. Только ему разрешено знать и про `orchestrator`, и про конкретные `ingestion`/`analytics`/`agent`:

- `main.py`, точка входа, один раз при старте создаёт реализации и передаёт их в `orchestrator` (конструктор/DI);
- `routes/` содержит тонкие HTTP-хендлеры, которые вызывают собранный `orchestrator` и сами ничего не создают.

Так оркестратор получает рабочие объекты, но зависит только от собственных интерфейсов.

## Модуль core

Общая инфраструктура, которой напрямую пользуются все серверные модули.

### `settings.py`

`Settings` на `pydantic-settings`, конкретный класс без интерфейса, composition root использует его инстанс напрямую. Поля (ключ и модель LLM-провайдера, `max_tool_calls`, TTL незавершённого `thread_id`, путь к чекпоинтеру LangGraph и т.п.) сопоставляются с переменными окружения по имени автоматически, без ручного `os.environ.get`. `.env` поддерживается, см. `backend/.env.example`.

### `llm.py`

Интерфейс `LLM` и реализация `OpenAiCompatibleLLM` поверх `langchain_openai.ChatOpenAI` (`base_url` + `api_key`, `bind_tools`/`with_structured_output`). Работает с любым OpenAI-совместимым провайдером (Neural Deep, llm7.io, tokenator.top и т.п.).

Раньше здесь был ручной клиент поверх `openai` SDK с самописными structured output и tool-calling, его заменило готовое решение. Проверка на `tokenator.top` показала, что нативный tool-calling работает надёжно, а схему из `response_format` модели (`glm-5.3-flash`, `deepseek-v4.1-flash-1214`) часто игнорируют. Поэтому структурированный ответ (категории импорта, проверка ответа агента, вердикты судей eval) всегда получаем вызовом тула.

Системный промпт передаётся обычным сообщением с `role="system"` внутри `messages`. У `LLM` два метода:

- `complete(messages, response_format=None, **params)`. Без `response_format` вызывает `self._model.ainvoke(messages)` и возвращает строку из `.content`. Если передан pydantic-класс, вызывает `self._model.with_structured_output(response_format, include_raw=True).ainvoke(messages)` и возвращает объект этого класса. `include_raw=True` нужен, чтобы при неудачном парсинге сырой ответ модели попал в `StructuredOutputError.raw_content`. Ответ не по схеме всегда даёт `StructuredOutputError`. Методом пользуется `agent`, без схемы и только для финального ответа, когда бюджет вызовов тулов исчерпан.
- `complete_with_tools(messages, tools, **params) -> ToolCallResult`. Нативный tool-calling через `self._model.bind_tools(tools, tool_choice="auto").ainvoke(messages)`, где `tools` содержит список JSON Schema тулов. С `tool_choice="auto"` модель может ответить обычным текстом, если тул не нужен. Выбор тула LangChain сам разбирает из `AIMessage.tool_calls`/`.content`. Невалидный JSON в аргументах он кладёт в `AIMessage.invalid_tool_calls`, а `OpenAiCompatibleLLM` превращает это в `ToolCallArgumentsError`. Методом пользуются `agent` (выбор тула в `LangGraphAgent`, тул `submit_review` в `AnswerReviewer`) и `ingestion` (тул `submit_categories`).

Общее для обоих методов поведение живёт внутри `OpenAiCompatibleLLM`, вызывающий код о нём не знает:

- **Rate-limit (задача E.18).** `InMemoryRateLimiter` из `langchain_core` передан в `ChatOpenAI(rate_limiter=...)` и применяется к каждому запросу, вручную `await rate_limiter.aacquire()` вызывать не нужно. Лимитер один на все вызовы через этот `LLM`, частота задаётся в `settings.llm_requests_per_minute`.
- **Повторы** при обрыве соединения/таймауте/429/5xx делает `ChatOpenAI(max_retries=settings.llm_max_retries)`, по умолчанию 5, со встроенным backoff openai SDK. Повторы внутри одного вызова не расходуют `max_tool_calls`.
- **Логирование (задача D.14).** Модель, токены и латентность пишутся на уровне INFO, промпт и ответ на DEBUG. Используется стандартный `logging.Logger` (`logging.getLogger(__name__)` в самом модуле, без инъекции через конструктор). Уровень и формат настраиваются один раз в `app/main.py` (`logging.basicConfig(level=settings.log_level, ...)`).

### `prompts.py`

`PromptReader`, конкретный класс с одним методом `read(path) -> str`, инкапсулирует доступ к файловой системе. Тексты промптов `core` не хранит. `ingestion` и `agent` держат свои `.md`-файлы у себя (`ingestion/prompts/`, `agent/prompts/`) и читают их при инициализации через инжектированный `PromptReader` (`prompt_reader.read(Path(__file__).parent / "prompts" / "...")`). Через composition root готовый текст не передаётся, иначе `app/main.py` пришлось бы знать пути чужих промптов.

### `schemas.py`

Общие pydantic-модели: `Transaction` (дата, описание, мерчант, сумма, валюта, MCC, категория, статус, метки) и enum'ы `Label`, `Category`, `Status`. Это контракт данных для `ingestion → analytics → agent → app`.

- `merchant` содержит нормализованное имя контрагента, которое воркфлоу извлекает из сырого `description` (в банковских описаниях много шума: маски карт, UTR/RRN, коды авторизации). По нему группируют операции детекторы подписок/регулярных платежей/дублей. Если извлечь имя не удалось, здесь `None`.
- `status` (`Status`: `completed`/`pending`/`failed`/`reversed`). Воркфлоу не отбрасывает неуспешные операции, а размечает их статусом (в эталонной Т‑Банк выписке из «Данные во время работы приложения» 592 `completed` и 1 `failed`). В агрегации (`get_summary`) по умолчанию участвуют только `completed`. Остальные видны в списке операций, но не искажают суммы.

### Формат `SummaryResult`

`SummaryResult` (`by_category`/`by_month` на бэке, `byCategory`/`byMonth` на фронте) содержит только два среза, которые
нужны дашборду по ТЗ («расходы по категориям и месяцам», `docs/checkpoint-1.md`):

- `byCategory: Record<string, number>`. Ключ: значение `Category` (`"groceries"`/`"dining"`/`"clothing"`/
  `"home_goods"`/`"electronics"`/`"general_retail"`/`"marketplaces"`/`"transport"`/`"travel"`/`"housing"`/
  `"utilities"`/`"health"`/`"entertainment"`/`"online_services"`/`"salary"`/`"other_income"`/`"transfers"`/
  `"cash"`/`"financial_services"`/`"other"`), значение: сумма `amount` операций с этой категорией.
- `byMonth: Record<string, number>`. Ключ: `"YYYY-MM"` (первые 7 символов `date` операции), значение: сумма
  `amount` операций за этот месяц.

Остальных атрибутов `Transaction` в нём нет осознанно:

- `merchant`/`mcc` нужны для списка конкретных операций, его даёт `get_transactions` с фильтром.
- `status` работает как фильтр: решает, участвует ли операция в сумме (по умолчанию `completed`, см. выше).
  Отдельного среза `byStatus` нет.
- `currency`: мультивалютность не входит в ТЗ, а складывать разные валюты без конвертации бессмысленно.
- подписки/регулярные платежи/дубли/аномалии (`labels`) получают списком операций через `get_transactions({ label })`.

Оба словаря считаются только над операциями, прошедшими `TransactionFilter` (пустой фильтр означает всю выписку).
При пустой выборке оба словаря равны `{}`, это не ошибка. Пример: `get_summary({})` на выписке из нескольких
категорий и месяцев вернёт `{"byCategory": {"groceries": -8640.07, "other": 72000.0, ...}, "byMonth":
{"2026-01": 61054.43, "2026-02": -4119.0}}`. `get_summary({"category": "groceries"})` вернёт `byCategory` с
одним ключом `"groceries"` и `byMonth` с помесячной разбивкой только по этой категории.

## Сменяемость бэкенда analytics (IndexedDB ↔ гипотетический Postgres)

`Tools`/`DataStore` заданы интерфейсами, поэтому реализацию `analytics` можно заменить: вместо текущей `IndexAnalytics` (MVP) подставить, например, гипотетическую `PostgresAnalytics`. Меняется одна строка в DI-сборке `app/main.py`, а `orchestrator`/`agent`/`app/routes` остаются прежними.

Внутри `analytics` **нет** слоя-репозитория, который достаёт сырые строки и агрегирует их на Python. Агрегацию считает само хранилище:

- в `IndexAnalytics` каждый метод `Tools` (`get_transactions`, `get_summary`) вызывает `interrupt()` и передаёт `args` на фронт. Выборку и агрегацию выполняет `storage` на клиенте и возвращает готовый результат;
- в `PostgresAnalytics` тот же метод выполнит SQL с `GROUP BY`/`WHERE` и получит агрегат от СУБД.

Метод только приводит результат к общей pydantic-схеме ответа. При смене бэкенда логику агрегации придётся продублировать в `storage` (JS/TS) и в SQL. Зато сырые строки (до ~600 на выписку) не гоняются по сети ради каждой агрегации.

## Инверсия зависимостей на фронтенде

Логика та же, что на бэкенде, цепочка `storage → gateway → ui` повторяет `analytics → agent → orchestrator`.

`ui` содержит бизнес-логику фронта (аналог `orchestrator`) и поэтому описывает интерфейс `Gateway` (`importStatement`, `getTransactions`, `getSummary`, `askChat`, `clearStatement`). Его реализует класс `HttpGateway` из модуля `gateway`. Там же весь HTTP и протокол чата (`need_data`/`thread_id`/цикл `/chat/message` ↔ `/chat/continue`, `/chat/stop`). `ui` про протокол не знает, он вызывает `gateway.askChat(question)` и получает готовый ответ.

Бэкенд не хранит выписку между запросами, источником правды служит IndexedDB. При старте `ui` вызывает `getTransactions()`, чтобы получить операции прошлого импорта, если он был. `HttpGateway.importStatement` после ответа `/statements/import` сам сохраняет операции в IndexedDB, а `getTransactions()`/`getSummary()` читают и агрегируют их. Всё это идёт через `ToolRunner` (тулы `save_transactions`/`get_transactions`/`get_summary`), без похода на бэкенд и вне протокола `need_data`. Выборку и агрегацию всегда делает `storage` над своей копией в IndexedDB, поэтому `transactions` в сигнатурах `Gateway` не передаётся.

`clearStatement()` сбрасывает текущую выписку: обрывает незавершённый `askChat`, чистит IndexedDB и сессию чата и вызывает `/chat/stop`. `importStatement` начинает с него же, поэтому ответ на вопрос по старой выписке не попадёт в чат новой.

Сессия чата (`thread_id` и видимые сообщения вместе с их `steps`) хранится в `ChatSessionStore` (`storage/chat-session-store.ts`) поверх интерфейса `KeyValueStore` (`ui/gateway.ts`). Реализация `BrowserStorage` пишет в `localStorage`, поэтому диалог переживает перезагрузку страницы. Срок жизни задаёт `CHAT_SESSION_TTL_SECONDS`, его держим равным `Settings.thread_ttl_seconds` на бэке.

Демо-режим (`?demo=1`) подставляет вместо `HttpGateway` реализацию `DemoGateway` (`ui/demo-gateway.ts`): синтетическая выписка и имитация чата без бэкенда.

`getTransactions`/`getSummary` принимают необязательный `TransactionFilter` (те же поля, что у бэкендового, дашборд использует часть из них). Без него они работают над всей текущей выпиской. `getSummary` без явного `status` в фильтре сам подставляет `completed` (см. «Модуль core» выше). Отдельного `getLabeled` в `Gateway` нет: метки уже лежат в каждой `Transaction`, поэтому достаточно `getTransactions({ label })` или фильтрации списка, загруженного в `ui`.

Чтобы обработать `need_data`, модулю `gateway` нужно выполнить тул и получить результат из IndexedDB. Для этого он описывает свой интерфейс `ToolRunner` (`runTool(tool, args): Promise<Result>`), а класс `IndexToolRunner` из `storage` его реализует.

Зависимость в обоих случаях идёт от реализации к потребителю: `gateway → ui` и `storage → gateway`. В рантайме каждый вызывает метод объекта, полученного снаружи (через параметр/конструктор), и конкретную реализацию не импортирует. Связывает всё composition root `frontend/main.ts`, аналог `app/main.py`. Только ему разрешено знать про `ui`, `gateway` и `storage` одновременно. Он создаёт `storage` и `ChatSessionStore`, передаёт их в `createGateway(storage, chatSession)`, а результат вместе с сессией чата передаёт в `initUi`.

Ответ агента в чате рендерится как markdown (`ui/markdown.ts`): `marked` парсит его в HTML, `dompurify` санитизирует перед вставкой через `innerHTML`. Текст ответа зависит от данных выписки (merchant/description), доверять ему как безопасному HTML нельзя. Вопрос пользователя выводится обычным текстом (`textContent`), без парсинга.

## Eval-пайплайны (`backend/tests/eval/`)

- `framework/`: общая инфраструктура, не знает про домен. `Grader`/`GradeResult`, кодовые грейдеры, грейдеры траектории, `LLMJudge` (LLM-as-a-judge со структурным вердиктом и кэшем), `calibrate`/`cohen_kappa` (калибровка судьи по размеченному набору), `DiskCache`/`RunStore`, `run_eval`/`EvalReport` и пороги для CI (`check_thresholds`).
- `agent/`: eval агента (Никита), датасет `data/dataset.json` на моке `Tools` (`FixtureTools` в обёртке `RecordingTools`). Метрики: hallucination rate (судья выдумок: числа ответа должны следовать из результатов тулов), refusal recall и ложные отказы (судья отказа), точность по ожидаемому числу (кодовый грейдер). Детерминированные тесты идут в `uv run pytest` с фейковыми LLM. Живой прогон: `uv run python -m tests.eval.agent.live_eval [--check]`.
  Смысловые гардрейлы агента (G2, G3, G5, G6, G8, G10) читают вердикт `AnswerReviewer` (`agent/answer_review.py`), это один дополнительный вызов LLM на ответ. Остальные гардрейлы написаны обычным кодом. Обобщаемость смысловых меряет `tests/eval/agent/guardrail_eval.py` на отложенном наборе `data/guardrail_holdout.json`, который не пересекается с `dataset.json`.
- `ingestion/`: eval воркфлоу импорта (Даниил), 74 выписки (2 254 операции) из `ingestion/statement_samples` и `data/`, прогон через `WorkflowIngestion`. Метрики: field accuracy, macro-F1 категорий, P/R/F1 по каждой метке. Пороги лежат в `THRESHOLDS` в `pipeline.py`. Живой прогон: `uv run python -m tests.eval.ingestion.live_eval [--check]`.

## Граф зависимостей (клиент + сервер)

IndexedDB не входит во фронтенд, это отдельная сущность браузера рядом с ним.

```mermaid
flowchart TB
    subgraph Клиент["Клиент (браузер)"]
        main["main.ts<br/>composition root фронта"]
        ui["ui<br/>дашборд, чат UI<br/>владеет Gateway"]
        gateway["gateway<br/>HttpGateway, ToolRunner"]
        storage["storage<br/>IndexToolRunner"]
        idb[("IndexedDB")]
        main --> ui
        main --> gateway
        main --> storage
        gateway --> ui
        storage --> gateway
        storage --> idb
    end

    subgraph Сервер["Сервер"]
        app["app<br/>composition root + роуты"]
        orchestrator["orchestrator<br/>Ingestion, DataStore, Agent"]
        ingestion["ingestion<br/>WorkflowIngestion"]
        analytics["analytics<br/>IndexAnalytics"]
        agent["agent<br/>LangGraphAgent, Tools"]
        core["core<br/>Settings, LLM, Transaction"]

        app --> orchestrator
        app --> ingestion
        app --> analytics
        app --> agent
        ingestion --> orchestrator
        analytics --> orchestrator
        analytics --> agent
        agent --> orchestrator
        app --> core
        orchestrator --> core
        ingestion --> core
        analytics --> core
        agent --> core
    end

    gateway -- "HTTP: /statements/import, /chat/message, /chat/continue, /chat/stop" --> app
```

Стрелка означает «зависит от», а на границе клиент/сервер «вызывает по HTTP».

На сервере `ingestion`/`analytics`/`agent` зависят от `orchestrator`, потому что реализуют его интерфейсы. В `core` ведёт стрелка от каждого серверного модуля (`app`, `orchestrator`, `ingestion`, `analytics`, `agent`): все они пользуются интерфейсом `LLM`, настройками `Settings` или общими схемами (`Transaction`).

На клиенте `gateway` реализует `Gateway` из `ui`, `storage` реализует `ToolRunner` из `gateway`, а `main.ts` связывает всех троих. В рантайме `ui` вызывает `gateway`, `gateway` вызывает `storage` и ходит в `app` по HTTP. `storage` обращается только к IndexedDB, а `ui` про HTTP и `storage` не знает.

Стрелки `app → gateway` нет и не должно быть: сервер никогда сам не вызывает клиента (нет WebSocket/push). `need_data` приходит в теле ответа на `POST /chat/message`, а следующий `POST /chat/continue` остаётся обычным вызовом `gateway → app`.

Аналитики (`/analytics/*`) в HTTP API нет. Суммы по категориям/месяцам и выборка по меткам считаются на фронте, `gateway` берёт их у `storage` (см. «Инверсия зависимостей на фронтенде» выше). Для `/chat/*` данные тоже достаются из IndexedDB, но через `need_data`/`ToolRunner`, см. ниже.

## API (верхнеуровнево)

- `POST /statements/import`: принимает файл (CSV/PDF), возвращает список нормализованных операций с категорией и метками.
- `POST /chat/message`: принимает вопрос пользователя, возвращает первый шаг диалога агента (см. ниже).
- `POST /chat/continue`: продолжает диалог агента данными, запрошенными у браузера.
- `POST /chat/stop`: отменяет незавершённый ответ, когда пользователь сбросил выписку или загрузил новую.

Импорт использует `pdfplumber` для чтения текста и координат колонок в PDF. Поддерживаются
текстовые выписки дебетовой карты Сбера, выписки по договору Т-Банка и проверенный формат выписки
расчётного счёта США с колонками прихода и расхода. Для CSV поддерживаются выгрузки Т-Банка
и выписки операций США с заголовком `Date,Description,Amount,Running Bal.`.
Файл с неподдерживаемой структурой или расходящимися остатками возвращает HTTP 422.

Категорию операции определяют правила по описанию, MCC и категории банка
(`statement_categories.py`). В LLM уходит только то, что они не распознали: пачками до 30
описаний, вызовом тула `submit_categories`, с таймаутом 30 секунд и одной повторной попыткой, если
ответ не по схеме. Если модель так и не ответила, операции получают `other`, импорт не падает.
Метки (подписки, регулярные платежи, дубли, аномалии) ставит код, без LLM.

Лимиты для всех POST-запросов проверяет `RequestLimits` (`app/limits.py`) до вызова роутов:

| Код | Когда |
|---|---|
| 411 | не указан размер запроса (`Content-Length`) |
| 413 | запрос больше 5 МБ |
| 429 | с одного адреса за минуту больше 20 запросов к `/statements/import`, 20 к `/chat/message` или 200 к `/chat/continue` |

В ответе есть `detail` с причиной, при 429 ещё и заголовок `Retry-After`. Адрес клиента берётся из последнего значения
`X-Forwarded-For`, его добавляет Caddy. Счётчики хранятся в памяти приложения и сбрасываются при перезапуске.
На фронте `HttpGateway` превращает 429 в `RequestLimitError`, а 413 и 422 при импорте в `StatementRejectedError`, и `ui`
показывает их текст пользователю.

Схемы (pydantic-модели в `app/routes/`, `orchestrator/interfaces.py`, `core/schemas.py`):

| Эндпоинт | Запрос | Ответ |
|---|---|---|
| `/statements/import` | multipart, поле `file` | `list[Transaction]` |
| `/chat/message` | `{ question, thread_id? }` | `ChatResult` |
| `/chat/continue` | `{ thread_id, result }` | `ChatResult` |
| `/chat/stop` | `{ thread_id }` | `{}` |

Формат `ChatResult`: `{ status: "need_data" | "done", thread_id, answer?, tool?, tool_args?, steps? }`.

`steps` показывает, как получен ответ (блок «Как посчитано» в чате). Это список `ChatStep` `{ tool, args, result }` в порядке
вызова, собранный из настоящих вызовов тулов, а не из текста модели. Приходит только вместе с `answer`:

| `tool` | `args` | `result` |
|---|---|---|
| `get_transactions` | `{ filter }` | `{ count }`, сами операции уже есть в браузере |
| `get_summary` | `{ filter, query }` | `{ группа: число }` |
| `calculate` | `{ expressions }` | `{ выражение: число }` |

`null` означает, что показывать нечего (отказ или ответ не по данным). `[]` означает, что новых вызовов не было и ответ
построен на данных предыдущих ответов диалога.

## Доступ агента к IndexedDB

У IndexedDB нет сетевого интерфейса, поэтому сервер не может обратиться к ней сам (RxDB/Dexie Cloud/PouchDB тоже только синхронизируют данные по инициативе клиента). Когда агенту для тула нужны операции, сервер приостанавливает прогон и просит фронт их достать. Это паттерн **client-side tools** (так же в LangChain `headless tools`, Cloudflare Agents, TanStack AI).

**Механизм (через LangGraph):**

1. `ui` вызывает `gateway.askChat(question)`, `HttpGateway` шлёт `POST /chat/message { question, thread_id }` и запускает или продолжает граф агента. Когда нужен тул, узел вызывает `interrupt()`, граф останавливается, а чекпоинтер сохраняет состояние под `thread_id`.
2. Бэкенд отвечает `gateway` (`ChatResult`): `{ "status": "need_data", "thread_id": "...", "tool": "...", "tool_args": {...} }`.
3. `gateway` вызывает `storage.runTool(tool, args)` через инжектированный `ToolRunner`. `storage` достаёт и агрегирует нужные строки из IndexedDB, `gateway` шлёт результат на `POST /chat/continue { thread_id, result }`.
4. Бэкенд возобновляет тот же граф (`Command(resume=...)`), LangGraph поднимает состояние по `thread_id`. Раунды повторяются, пока агент не вернёт финальный ответ: `{ "status": "done", "answer": "...", "steps": [...] }`. `gateway` отдаёт его как `ChatAnswer` (`{ text, steps }`), результат промиса `askChat()`.

Весь цикл спрятан внутри `gateway.askChat()`: `ui` ждёт промис и не знает ни про `thread_id`, ни про `storage`.

Детали:

- `HttpGateway` хранит `thread_id` между вопросами в `ChatSessionStore` и сбрасывает его только при загрузке новой выписки. Историю диалога в рамках одного `thread_id` дочитывает `LangGraphAgent.ask()` через `aget_state()`.
- Все тулы `analytics/*` (агрегации, выборка по меткам) работают над строками выписки, поэтому все они client-side. Единственный серверный тул, `calculate`, считает по уже полученным числам. Он выполняется прямо в узле графа, без `interrupt()`, и в интерфейс `Tools` не входит.
- Чекпоинтер в проде `AsyncRedisSaver` (`langgraph-checkpoint-redis`). Ему нужен Redis с модулями RedisJSON+RediSearch, то есть образ `redis/redis-stack-server`, обычный `redis` не подойдёт. В тестах агента используется `MemorySaver` (см. `backend/agent/langgraph_agent.py`).

**Как `interrupt()` устроен механически.** Снаружи тул выглядит как обычная функция (`get_transactions(filter) -> list[Transaction]`). Внутри `interrupt(payload)` бросает исключение (`GraphInterrupt`), и оно идёт вверх по стеку вызовов (`analytics → agent → orchestrator → app/routes`). Движок LangGraph его ловит, сериализует состояние графа под `thread_id` и возвращает управление вызвавшему граф (`app/routes`). До своего `return` функция тула в этот момент не доходит.

При `Command(resume=result)` движок **заново выполняет узел графа с начала**. Для уже пройденного по счёту вызова `interrupt()` он подставляет `result` вместо исключения, и функция тула наконец возвращает результат.

Всё, что стоит в узле *до* `interrupt()`, при resume выполнится повторно. Там не должно быть недетерминированных действий и побочных эффектов (второй вызов LLM и т.п.). Поэтому выбор тула LLM-ом и сам вызов тула разнесены по разным узлам графа (llm-node → tool-node), и при resume перевыполняется только tool-node.

Гипотетическая `PostgresAnalytics` (см. «Сменяемость бэкенда analytics» выше) `interrupt()` не вызывает: функция считает и возвращает результат за один проход.

**Конвенции поверх этого:**

- **Каталог тулов.** Контракт между `gateway` и `storage` (оба ведёт Никита). `get_transactions` и `get_summary` принимают плоский `TransactionFilter` и отдают список операций и `SummaryResult` для дашборда. `get_summary_query` принимает `{ filter, query }` и отдаёт агентский агрегат с `group_by`/`metric` (так на фронт уходит `Tools.get_summary`, имя другое, чтобы не путать два формата результата). `save_transactions` принимает `{ transactions }`. Каталогом пользуется агент (через `need_data`/`tool_args`) и сам `HttpGateway` напрямую, для записи операций после импорта и для дашборда. Контракт между Никитой и Александром состоит только из `Gateway` (`importStatement`/`getTransactions`/`getSummary`/`askChat`/`clearStatement`).
- **Калькулятор** (`agent/calculator.py`, тул `calculate`). До 10 арифметических выражений (`+ - * /`, скобки) за один вызов. Агент обязан считать им любое число, которого нет в результатах тулов дословно: G1 отклоняет ответ с числом, которое не удалось вывести из данных.
- **Исправление чисел.** Если нарушена проверка чисел (G1 или G9), черновик один раз за вопрос возвращается модели с замечанием, и новый ответ проходит все гардрейлы заново. Если не помогло, пользователь получает отказ. Остальные гардрейлы заменяют ответ отказом сразу.
- **Лимит вызовов тулов на вопрос** (`Settings.max_tool_calls`, по умолчанию 10). Защищает от зацикливания и лишних вызовов LLM-провайдера. Считаются все вызовы, включая `calculate` и вызовы с ошибкой в аргументах. Когда лимит исчерпан, агент отвечает по уже полученным данным. Гардрейл G7 проверяет то же число: агент передаёт его в контекст гардрейлов. Rate-limit работает отдельно, внутри `core.LLM` (см. «Модуль core»).
- **TTL на `thread_id`** (`Settings.thread_ttl_seconds`, 30 минут). Скользящее окно неактивности чекпоинта в Redis: `refresh_on_read` сдвигает его при каждом обращении к треду, длину всего разговора оно не ограничивает. Если тред не трогали дольше TTL, чекпоинт протухает сам, даже когда вкладка открыта. Фронт тогда начинает диалог заново с тем же `thread_id`, и для агента это неотличимо от первого вопроса нового треда.
- **Валидация.** Весь ввод от фронта (включая присланные тулу данные и args) валидируется pydantic-схемой на сервере, агенту не доверяем вслепую.
