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

export interface Gateway {
  importStatement(file: File): Promise<Transaction[]>;
  getTransactions(): Promise<Transaction[]>;
  getSummary(transactions: Transaction[]): Promise<SummaryResult>;
  getLabeled(transactions: Transaction[], label: Label): Promise<Transaction[]>;
  askChat(question: string): Promise<string>;
}
