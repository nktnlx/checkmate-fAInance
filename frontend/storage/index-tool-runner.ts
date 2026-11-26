import type { ToolResult, ToolRunner } from "../gateway/interfaces";
import type { Label, Transaction } from "../ui/gateway";

const DB_NAME = "checkmate-fainance";
const DB_VERSION = 1;
const STORE_NAME = "transactions";
const LABELS_INDEX = "labels";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore(STORE_NAME, { keyPath: "id" });
      store.createIndex(LABELS_INDEX, "labels", { multiEntry: true });
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function promisifyRequest<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function promisifyTransaction(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });
}

export class IndexToolRunner implements ToolRunner {
  async runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult> {
    switch (tool) {
      case "save_transactions":
        await this.saveTransactions((args.transactions as Transaction[] | undefined) ?? []);
        return {};
      case "get_transactions":
        return { transactions: await this.getAllTransactions() };
      case "get_summary":
        return await this.getSummary();
      case "get_labeled":
        return { transactions: await this.getLabeled(args.label as Label) };
      default:
        return {};
    }
  }

  private async saveTransactions(transactions: Transaction[]): Promise<void> {
    const db = await openDb();
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);

    // Новый импорт заменяет предыдущую выписку целиком, а не дополняет её.
    store.clear();
    for (const transaction of transactions) {
      store.put(transaction);
    }

    await promisifyTransaction(tx);
    db.close();
  }

  private async getAllTransactions(): Promise<Transaction[]> {
    const db = await openDb();
    const tx = db.transaction(STORE_NAME, "readonly");
    const transactions = await promisifyRequest<Transaction[]>(tx.objectStore(STORE_NAME).getAll());
    db.close();
    return transactions;
  }

  private async getSummary(): Promise<ToolResult> {
    const byCategory: Record<string, number> = {};
    const byMonth: Record<string, number> = {};

    for (const transaction of await this.getAllTransactions()) {
      byCategory[transaction.category] = (byCategory[transaction.category] ?? 0) + transaction.amount;

      const month = transaction.date.slice(0, 7);
      byMonth[month] = (byMonth[month] ?? 0) + transaction.amount;
    }

    return { byCategory, byMonth };
  }

  private async getLabeled(label: Label): Promise<Transaction[]> {
    const db = await openDb();
    const tx = db.transaction(STORE_NAME, "readonly");
    const index = tx.objectStore(STORE_NAME).index(LABELS_INDEX);
    const transactions = await promisifyRequest<Transaction[]>(index.getAll(label));
    db.close();
    return transactions;
  }
}
