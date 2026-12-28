export type Label = "subscription" | "recurring" | "duplicate" | "anomaly";

export type Status = "completed" | "pending" | "failed" | "reversed";

export interface Transaction {
  id: string;
  date: string;
  description: string;
  merchant: string | null;
  amount: number;
  currency: string;
  mcc: string | null;
  category: string;
  status: Status;
  labels: Label[];
}

export interface SummaryResult {
  byCategory: Record<string, number>;
  byMonth: Record<string, number>;
}

// Сужает getTransactions/getSummary до подмножества операций (конкретная метка,
// категория, статус, мерчант или период) — без фильтра оба метода работают над
// всей текущей выпиской.
//
// statuses/direction/order_by/order_dir/limit — зеркало расширенного
// TransactionFilter из backend/agent/interfaces.py (F1, group_by/сортировка/
// multi-status для тулов агента); Gateway.getTransactions/getSummary (дашборд)
// их не использует, но тот же тип и тот же IndexToolRunner обслуживают и
// дашборд, и агента (см. HttpGateway.askChat), поэтому поля определены здесь же.
export interface TransactionFilter {
  label?: Label;
  category?: string;
  status?: Status;
  statuses?: Status[];
  direction?: "income" | "expense";
  merchant?: string;
  dateFrom?: string;
  dateTo?: string;
  order_by?: "date" | "amount" | "amount_abs";
  order_dir?: "asc" | "desc";
  limit?: number;
}

// Агентский запрос/результат агрегации (backend agent.interfaces.SummaryQuery/
// AgentSummaryResult) — отдельный от дашбордового SummaryResult (byCategory/
// byMonth), который остаётся зафиксированным форматом Gateway.getSummary.
export interface SummaryQuery {
  group_by: "category" | "month" | "merchant" | "label" | "none";
  metric: "sum" | "count";
}

export interface AgentSummaryResult {
  group_by: SummaryQuery["group_by"];
  metric: SummaryQuery["metric"];
  values: Record<string, number>;
}

// Шаг «Как посчитано»: настоящий вызов тула агентом (зеркало ChatStep из
// backend/orchestrator/interfaces.py; формат result по тулам — docs/conventions.md).
export type ChatStep =
  | { tool: "get_transactions"; args: { filter: TransactionFilter }; result: { count: number } }
  | {
      tool: "get_summary";
      args: { filter: TransactionFilter; query: SummaryQuery };
      result: Record<string, number>;
    }
  | { tool: "calculate"; args: { expressions: string[] }; result: Record<string, number> };

export interface ChatAnswer {
  text: string;
  // null — показывать нечего (отказ, ответ не по данным); [] — ответ построен
  // на данных предыдущих ответов диалога, новых запросов не было.
  steps: ChatStep[] | null;
}

// importStatement бросает её, если выписка не подошла: message написан для пользователя,
// его можно показать как есть. Остальные ошибки — внутренние, их текст не показываем.
export class StatementRejectedError extends Error {}

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(filter?: TransactionFilter): Promise<Transaction[]>;
  getSummary(filter?: TransactionFilter): Promise<SummaryResult>;
  askChat(question: string): Promise<ChatAnswer>;
  // Сбрасывает текущую выписку и чат вне загрузки новой: обрывает зависший
  // askChat (если есть), чистит IndexedDB/chatSession и уведомляет бэкенд,
  // чтобы он прервал обработку текущего треда, если она ещё идёт — иначе её
  // ответ допишется уже в чат следующей выписки (см. HttpGateway.clearStatement).
  clearStatement(): Promise<void>;
}

// Персистентность чата (threadId + видимый лог) между HttpGateway и ui/index.ts
// — см. storage/chat-session-store.ts. Простое key-value хранилище, а не
// IndexedDB: данных мало (пара строк), не нужны ни индексы, ни транзакции —
// localStorage синхронен и ровно нужного размера; реализация — BrowserStorage
// в storage/browser-storage.ts, инжектируется ради тестируемости (без неё
// юнит-тесты не подменят localStorage на фейк).
export interface KeyValueStore {
  get(key: string): string | null;
  set(key: string, value: string): void;
  remove(key: string): void;
}

export interface ChatMessage {
  kind: "user" | "answer";
  text: string;
  steps?: ChatStep[] | null;
}

// Зеркало backend Settings.thread_ttl_seconds (скользящее окно неактивности
// чекпоинта агента в Redis) — держать в синхроне, если то число изменится.
export const CHAT_SESSION_TTL_SECONDS = 1800;
