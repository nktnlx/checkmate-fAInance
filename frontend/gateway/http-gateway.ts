import type { ChatSessionStore } from "../storage/chat-session-store";
import {
  type ChatAnswer,
  type ChatStep,
  type Gateway,
  StatementRejectedError,
  type SummaryResult,
  type Transaction,
  type TransactionFilter,
} from "../ui/gateway";
import type { ToolRunner } from "./interfaces";

interface ChatResponse {
  status: "need_data" | "done";
  thread_id: string;
  answer?: string;
  steps?: ChatStep[] | null;
  tool?: string;
  tool_args?: Record<string, unknown>;
}

const MAX_ATTEMPTS = 3;

async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const send = () =>
    fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });

  let response = await send();
  // 408 отдаёт прокси, когда тело запроса до бэкенда не дошло (см. deploy/Caddyfile).
  // Другие ошибки не повторяем: /chat/continue мог уже выполниться, и агент принял бы
  // старый результат за ответ на свой следующий запрос данных.
  for (let attempt = 1; response.status === 408 && attempt < MAX_ATTEMPTS; attempt++) {
    response = await send();
  }

  if (!response.ok) {
    throw new Error(`${path} вернул ${response.status}`);
  }

  return (await response.json()) as T;
}

export class HttpGateway implements Gateway {
  // Многоходовой диалог: тот же thread_id переиспользуется на следующих
  // вопросах этой же загруженной выписки (бэкенд сам достраивает историю —
  // см. LangGraphAgent.ask), поэтому вопрос 2 может опираться на ответ 1.
  // Хранится в ChatSessionStore (localStorage), а не в поле этого класса —
  // переживает перезагрузку страницы, пока жива сама выписка. Сброс — только
  // при загрузке новой выписки (новый контекст для чата). Это внутреннее
  // состояние реализации, не часть интерфейса Gateway/контракта ToolRunner —
  // askChat(question) снаружи выглядит так же, как раньше.
  constructor(
    private readonly toolRunner: ToolRunner,
    private readonly chatSession: ChatSessionStore,
  ) {}

  // Текущий в-полёте askChat (если есть) — clearStatement() обрывает именно
  // его, чтобы ответ на вопрос по СТАРОЙ выписке не дописался в чат новой
  // (см. Gateway.clearStatement).
  private chatAbortController: AbortController | null = null;

  async importStatement(file: File): Promise<Transaction[]> {
    await this.clearStatement();

    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/statements/import", {
      method: "POST",
      body: formData,
    });

    if (response.status === 422) {
      // Текстом detail приходит только для StatementError (backend/app/main.py);
      // у ошибок валидации самого FastAPI там список.
      const { detail } = (await response.json()) as { detail?: unknown };
      if (typeof detail === "string") throw new StatementRejectedError(detail);
    }
    if (!response.ok) {
      throw new Error(`/statements/import вернул ${response.status}`);
    }

    const transactions = (await response.json()) as Transaction[];
    // Бэкенд ничего не хранит — операции сразу же кладём в IndexedDB через storage,
    // чтобы дашборд мог их потом перечитать без повторного похода на бэк.
    await this.toolRunner.runTool("save_transactions", { transactions });

    return transactions;
  }

  async clearStatement(): Promise<void> {
    const threadId = this.chatSession.loadThreadId();

    this.chatAbortController?.abort();
    this.chatAbortController = null;
    this.chatSession.clear();
    await this.toolRunner.runTool("save_transactions", { transactions: [] });

    if (threadId) {
      try {
        await postJson("/chat/stop", { thread_id: threadId });
      } catch {
        // best-effort — недоступность бэкенда не должна блокировать смену выписки
      }
    }
  }

  async getTransactions(filter: TransactionFilter = {}): Promise<Transaction[]> {
    const result = await this.toolRunner.runTool("get_transactions", { ...filter });
    return (result.transactions as Transaction[] | undefined) ?? [];
  }

  async getSummary(filter: TransactionFilter = {}): Promise<SummaryResult> {
    // Агрегация — дело storage над его копией в IndexedDB, гонять сюда весь список
    // операций по HTTP ради того же самого расчёта на Python незачем.
    const result = await this.toolRunner.runTool("get_summary", { ...filter });
    return {
      byCategory: (result.byCategory as Record<string, number> | undefined) ?? {},
      byMonth: (result.byMonth as Record<string, number> | undefined) ?? {},
    };
  }

  async askChat(question: string): Promise<ChatAnswer> {
    const controller = new AbortController();
    this.chatAbortController = controller;

    try {
      let response = await postJson<ChatResponse>(
        "/chat/message",
        { question, thread_id: this.chatSession.loadThreadId() },
        controller.signal,
      );

      while (response.status === "need_data") {
        const result = await this.toolRunner.runTool(response.tool ?? "", response.tool_args ?? {});
        response = await postJson<ChatResponse>(
          "/chat/continue",
          { thread_id: response.thread_id, result },
          controller.signal,
        );
      }

      this.chatSession.saveThreadId(response.thread_id);
      return { text: response.answer ?? "", steps: response.steps ?? null };
    } finally {
      if (this.chatAbortController === controller) {
        this.chatAbortController = null;
      }
    }
  }
}
