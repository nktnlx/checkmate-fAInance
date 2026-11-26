export type Label = "subscription" | "recurring" | "duplicate" | "anomaly";

export interface Transaction {
  id: string;
  date: string;
  description: string;
  amount: number;
  currency: string;
  mcc: string | null;
  category: string;
  labels: Label[];
}

export interface SummaryResult {
  byCategory: Record<string, number>;
  byMonth: Record<string, number>;
}

// Фильтр, по которому storage отбирает операции перед выдачей/агрегацией — общий
// для get_transactions и get_summary, что в дашборде (без фильтра — вся выписка
// или конкретная метка/категория/период), что в тулах агента (те же поля в args).
export interface TransactionFilter {
  label?: Label;
  category?: string;
  dateFrom?: string;
  dateTo?: string;
}

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(filter?: TransactionFilter): Promise<Transaction[]>;
  getSummary(filter?: TransactionFilter): Promise<SummaryResult>;
  askChat(question: string): Promise<string>;
}
