import type { ChatAnswer, ChatStep, Gateway, SummaryResult, Transaction, TransactionFilter } from "./gateway";

const DEMO_TRANSACTIONS: Transaction[] = [
  {
    id: "demo-001",
    date: "2026-01-03",
    description: "Покупка продуктов",
    merchant: "Пятёрочка",
    amount: -2340,
    currency: "RUB",
    mcc: "5411",
    category: "groceries",
    status: "completed",
    labels: [],
  },
  {
    id: "demo-002",
    date: "2026-01-05",
    description: "Зачисление зарплаты",
    merchant: "Работодатель",
    amount: 78000,
    currency: "RUB",
    mcc: null,
    category: "other",
    status: "completed",
    labels: [],
  },
  {
    id: "demo-003",
    date: "2026-01-15",
    description: "Поездка на такси",
    merchant: "Яндекс Go",
    amount: -540,
    currency: "RUB",
    mcc: "4121",
    category: "transport",
    status: "completed",
    labels: [],
  },
  {
    id: "demo-004",
    date: "2026-01-27",
    description: "Коммунальные услуги",
    merchant: "Городские сети",
    amount: -4250,
    currency: "RUB",
    mcc: null,
    category: "utilities",
    status: "completed",
    labels: ["recurring"],
  },
  {
    id: "demo-005",
    date: "2026-02-01",
    description: "Подписка на музыку",
    merchant: "Яндекс Плюс",
    amount: -399,
    currency: "RUB",
    mcc: null,
    category: "entertainment",
    status: "completed",
    labels: ["subscription", "recurring"],
  },
  {
    id: "demo-006",
    date: "2026-02-08",
    description: "Кофе",
    merchant: "Кофейня у дома",
    amount: -350,
    currency: "RUB",
    mcc: "5814",
    category: "other",
    status: "completed",
    labels: [],
  },
  {
    id: "demo-007",
    date: "2026-02-14",
    description: "Покупка продуктов",
    merchant: "Пятёрочка",
    amount: -500,
    currency: "RUB",
    mcc: "5411",
    category: "groceries",
    status: "completed",
    labels: ["duplicate"],
  },
  {
    id: "demo-008",
    date: "2026-02-14",
    description: "Покупка продуктов",
    merchant: "Пятёрочка",
    amount: -500,
    currency: "RUB",
    mcc: "5411",
    category: "groceries",
    status: "completed",
    labels: ["duplicate"],
  },
  {
    id: "demo-009",
    date: "2026-02-20",
    description: "Покупка техники",
    merchant: "Техномаркет",
    amount: -24000,
    currency: "RUB",
    mcc: null,
    category: "other",
    status: "completed",
    labels: ["anomaly"],
  },
  {
    id: "demo-010",
    date: "2026-02-21",
    description: "Покупка в аптеке",
    merchant: "Аптека",
    amount: -1280.5,
    currency: "RUB",
    mcc: "5912",
    category: "health",
    status: "pending",
    labels: [],
  },
];

export class DemoGateway implements Gateway {
  constructor(private readonly resetChat: () => void) {}

  async importStatement(_file: File): Promise<Transaction[]> {
    await this.clearStatement();
    return this.copyTransactions(DEMO_TRANSACTIONS);
  }

  async clearStatement(): Promise<void> {
    this.resetChat();
  }

  async getTransactions(filter: TransactionFilter = {}): Promise<Transaction[]> {
    let rows = DEMO_TRANSACTIONS.filter((transaction) => {
      if (filter.label && !transaction.labels.includes(filter.label)) return false;
      if (filter.category && transaction.category !== filter.category) return false;
      if (filter.statuses?.length && !filter.statuses.includes(transaction.status)) return false;
      if (!filter.statuses?.length && filter.status && transaction.status !== filter.status) return false;
      if (filter.direction === "income" && transaction.amount <= 0) return false;
      if (filter.direction === "expense" && transaction.amount >= 0) return false;
      if (filter.merchant && transaction.merchant !== filter.merchant) return false;
      if (filter.dateFrom && transaction.date < filter.dateFrom) return false;
      if (filter.dateTo && transaction.date > filter.dateTo) return false;
      return true;
    });

    if (filter.order_by) {
      const direction = filter.order_dir === "desc" ? -1 : 1;
      const value = (transaction: Transaction): number | string => {
        if (filter.order_by === "amount_abs") return Math.abs(transaction.amount);
        if (filter.order_by === "amount") return transaction.amount;
        return transaction.date;
      };
      rows = [...rows].sort((a, b) => {
        const left = value(a);
        const right = value(b);
        return left === right ? 0 : left < right ? -direction : direction;
      });
    }

    if (filter.limit != null) rows = rows.slice(0, filter.limit);
    return this.copyTransactions(rows);
  }

  async getSummary(filter: TransactionFilter = {}): Promise<SummaryResult> {
    const transactions = await this.getTransactions(
      filter.status || filter.statuses?.length ? filter : { ...filter, status: "completed" },
    );
    const byCategory: Record<string, number> = {};
    const byMonth: Record<string, number> = {};

    for (const transaction of transactions) {
      byCategory[transaction.category] = (byCategory[transaction.category] ?? 0) + transaction.amount;
      const month = transaction.date.slice(0, 7);
      byMonth[month] = (byMonth[month] ?? 0) + transaction.amount;
    }

    return { byCategory, byMonth };
  }

  async askChat(question: string): Promise<ChatAnswer> {
    const normalized = question.toLocaleLowerCase("ru-RU");
    let answer: string;
    let step: ChatStep;

    if (normalized.includes("подпис")) {
      const subscriptions = DEMO_TRANSACTIONS.filter((transaction) =>
        transaction.labels.includes("subscription"),
      );
      answer = `В примере найдена подписка: ${subscriptions
        .map((transaction) => transaction.merchant ?? transaction.description)
        .join(", ")}.`;
      step = {
        tool: "get_transactions",
        args: { filter: { label: "subscription" } },
        result: { count: subscriptions.length },
      };
    } else if (normalized.includes("продукт") || normalized.includes("еда")) {
      const groceries = DEMO_TRANSACTIONS.filter(
        (transaction) => transaction.category === "groceries" && transaction.status === "completed",
      );
      const total = groceries.reduce((sum, transaction) => sum + transaction.amount, 0);
      answer = `В примере на продукты потрачено ${Math.abs(total).toLocaleString("ru-RU")} ₽.`;
      step = {
        tool: "get_summary",
        args: { filter: { category: "groceries" }, query: { group_by: "none", metric: "sum" } },
        result: { total },
      };
    } else {
      answer = `В демо-выписке ${DEMO_TRANSACTIONS.length} операций за январь и февраль 2026 года.`;
      step = { tool: "get_transactions", args: { filter: {} }, result: { count: DEMO_TRANSACTIONS.length } };
    }

    return {
      text: `${answer}\n\nДемонстрационный ответ: настоящий агент и LLM не вызываются.`,
      steps: [step],
    };
  }

  private copyTransactions(transactions: Transaction[]): Transaction[] {
    return transactions.map((transaction) => ({ ...transaction, labels: [...transaction.labels] }));
  }
}
