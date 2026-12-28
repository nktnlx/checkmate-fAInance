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

export interface SummaryQuery {
  group_by: "category" | "month" | "merchant" | "label" | "none";
  metric: "sum" | "count";
}

export interface AgentSummaryResult {
  group_by: SummaryQuery["group_by"];
  metric: SummaryQuery["metric"];
  values: Record<string, number>;
}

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
  steps: ChatStep[] | null;
}

export class StatementRejectedError extends Error {}

export class RequestLimitError extends Error {}

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(filter?: TransactionFilter): Promise<Transaction[]>;
  getSummary(filter?: TransactionFilter): Promise<SummaryResult>;
  askChat(question: string): Promise<ChatAnswer>;
  clearStatement(): Promise<void>;
}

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

export const CHAT_SESSION_TTL_SECONDS = 1800;
