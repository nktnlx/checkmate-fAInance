import type { ChatSessionStore } from "../storage/chat-session-store";
import type { Gateway, SummaryResult, Transaction, TransactionFilter } from "../ui/gateway";
import type { ToolRunner } from "./interfaces";

interface ChatResponse {
  status: "need_data" | "done";
  thread_id: string;
  answer?: string;
  tool?: string;
  tool_args?: Record<string, unknown>;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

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

  async importStatement(file: File): Promise<Transaction[]> {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/statements/import", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`/statements/import вернул ${response.status}`);
    }

    const transactions = (await response.json()) as Transaction[];
    // Бэкенд ничего не хранит — операции сразу же кладём в IndexedDB через storage,
    // чтобы дашборд мог их потом перечитать без повторного похода на бэк.
    await this.toolRunner.runTool("save_transactions", { transactions });
    this.chatSession.clear();

    return transactions;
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

  async askChat(question: string): Promise<string> {
    let response = await postJson<ChatResponse>("/chat/message", {
      question,
      thread_id: this.chatSession.loadThreadId(),
    });

    while (response.status === "need_data") {
      const result = await this.toolRunner.runTool(response.tool ?? "", response.tool_args ?? {});
      response = await postJson<ChatResponse>("/chat/continue", {
        thread_id: response.thread_id,
        result,
      });
    }

    this.chatSession.saveThreadId(response.thread_id);
    return response.answer ?? "";
  }
}
