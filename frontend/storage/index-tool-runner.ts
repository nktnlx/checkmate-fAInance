import type { ToolResult, ToolRunner } from "../gateway/interfaces";
import type { Transaction, TransactionFilter } from "../ui/gateway";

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

function matchesFilter(transaction: Transaction, filter: TransactionFilter): boolean {
  if (filter.label && !transaction.labels.includes(filter.label)) return false;
  if (filter.category && transaction.category !== filter.category) return false;
  if (filter.status && transaction.status !== filter.status) return false;
  if (filter.merchant && transaction.merchant !== filter.merchant) return false;
  if (filter.dateFrom && transaction.date < filter.dateFrom) return false;
  if (filter.dateTo && transaction.date > filter.dateTo) return false;
  return true;
}

export class IndexToolRunner implements ToolRunner {
  async runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult> {
    const filter = args as TransactionFilter;

    switch (tool) {
      case "save_transactions":
        await this.saveTransactions((args.transactions as Transaction[] | undefined) ?? []);
        return {};
      case "get_transactions":
        return { transactions: await this.getFilteredTransactions(filter) };
      case "get_summary":
        return await this.getSummary(filter);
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

  private async getFilteredTransactions(filter: TransactionFilter): Promise<Transaction[]> {
    const db = await openDb();
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);

    // Метка — единственное проиндексированное поле, поэтому при её наличии в
    // фильтре сужаем выборку индексом; остальные условия (категория, период)
    // дешёво проверяются уже на небольшом результате.
    const candidates = filter.label
      ? await promisifyRequest<Transaction[]>(store.index(LABELS_INDEX).getAll(filter.label))
      : await promisifyRequest<Transaction[]>(store.getAll());

    db.close();
    return candidates.filter((transaction) => matchesFilter(transaction, filter));
  }

  private async getSummary(filter: TransactionFilter): Promise<ToolResult> {
    const byCategory: Record<string, number> = {};
    const byMonth: Record<string, number> = {};

    // Без явного статуса в фильтре в сумму идут только проведённые операции —
    // отклонённые/отменённые/висящие деньги со счёта не списывают и не должны
    // искажать траты.
    const effectiveFilter: TransactionFilter = filter.status ? filter : { ...filter, status: "completed" };

    for (const transaction of await this.getFilteredTransactions(effectiveFilter)) {
      byCategory[transaction.category] = (byCategory[transaction.category] ?? 0) + transaction.amount;

      const month = transaction.date.slice(0, 7);
      byMonth[month] = (byMonth[month] ?? 0) + transaction.amount;
    }

    return { byCategory, byMonth };
  }
}
