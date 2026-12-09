# checkmate-fAInance

Аналитик банковских выписок: загружаете CSV/PDF — получаете дашборд по категориям, подпискам, дублям
и аномалиям, а дальше можно спросить чат-агента про свои траты на естественном языке.

## Команда

| | Зона ответственности |
|---|---|
| **Бортников Даниил** | Данные + воркфлоу импорта: разбор выписки, категоризация, метки |
| **Козлов Никита** | Модуль данных + агент/чат + интеграция (`analytics`, `agent`, `storage`, `gateway`) |
| **Никитин Александр** | UI + защита: дашборд, чат UI, питч |

## Архитектура

Бэкенд не хранит выписку — источник правды это IndexedDB в браузере; сервер только парсит, считает и
отвечает чат-агентом. Подробности и границы интерфейсов — в [docs/conventions.md](docs/conventions.md).

![Граф зависимостей модулей](docs/module-graph.svg)

## Стек

- **Backend** — Python, FastAPI, LangGraph, [uv](https://docs.astral.sh/uv/)
- **Frontend** — TypeScript, Vite, IndexedDB, [pnpm](https://pnpm.io/)
- **Docker** — единая сборка, бэкенд отдаёт собранный фронт как статику

## Быстрый старт

```bash
docker compose up --build
```

Откроется на [localhost:8000](http://localhost:8000). Для разработки по отдельности — `cd backend && uv sync`
и `cd frontend && pnpm install`, команды запуска — в [CLAUDE.md](CLAUDE.md).

### UI-демо без бэкенда и LLM

Чтобы посмотреть интерфейс с синтетической выпиской и имитацией чата, соберите отдельный UI-only образ:

```bash
cd frontend
docker build -f Dockerfile.ui -t checkmate-ui-demo .
docker run --rm -p 8080:80 checkmate-ui-demo
```

Откройте [localhost:8080/?demo=1](http://localhost:8080/?demo=1). В этом режиме файл не отправляется,
а ответы чата имитируются; для остановки нажмите `Ctrl+C`.

## Статус проекта

Прогресс по чекпоинтам — в [ToDo.md](docs/ToDo.md).
