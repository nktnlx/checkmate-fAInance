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

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(filter?: TransactionFilter): Promise<Transaction[]>;
  getSummary(filter?: TransactionFilter): Promise<SummaryResult>;
  askChat(question: string): Promise<string>;
}
