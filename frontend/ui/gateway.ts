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
export interface TransactionFilter {
  label?: Label;
  category?: string;
  status?: Status;
  merchant?: string;
  dateFrom?: string;
  dateTo?: string;
}

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(filter?: TransactionFilter): Promise<Transaction[]>;
  getSummary(filter?: TransactionFilter): Promise<SummaryResult>;
  askChat(question: string): Promise<string>;
}
