import type { ToolResult, ToolRunner } from "../gateway/interfaces";
import type { SummaryQuery, Transaction, TransactionFilter } from "../ui/gateway";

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

export function matchesFilter(transaction: Transaction, filter: TransactionFilter): boolean {
  if (filter.label && !transaction.labels.includes(filter.label)) return false;
  if (filter.category && transaction.category !== filter.category) return false;
  // statuses (multi-value) перекрывает одиночный status, если задан — по
  // контракту агента (backend/agent/interfaces.py) это два альтернативных
  // способа задать один и тот же фильтр, не два независимых условия.
  if (filter.statuses && filter.statuses.length > 0) {
    if (!filter.statuses.includes(transaction.status)) return false;
  } else if (filter.status && transaction.status !== filter.status) {
    return false;
  }
  if (filter.direction === "income" && transaction.amount <= 0) return false;
  if (filter.direction === "expense" && transaction.amount >= 0) return false;
  if (filter.merchant && transaction.merchant !== filter.merchant) return false;
  if (filter.dateFrom && transaction.date < filter.dateFrom) return false;
  if (filter.dateTo && transaction.date > filter.dateTo) return false;
  return true;
}

export function sortAndLimit(rows: Transaction[], filter: TransactionFilter): Transaction[] {
  let result = rows;
  if (filter.order_by) {
    const key = filter.order_by;
    const dir = filter.order_dir === "desc" ? -1 : 1;
    const valueOf = (row: Transaction): number | string => {
      if (key === "amount_abs") return Math.abs(row.amount);
      if (key === "amount") return row.amount;
      return row.date;
    };
    result = [...result].sort((a, b) => {
      const av = valueOf(a);
      const bv = valueOf(b);
      if (av === bv) return 0;
      return av < bv ? -dir : dir;
    });
  }
  // filter.limit !== undefined истинно и для null (бэкенд всегда шлёт все поля
  // TransactionFilter явно, неустановленные — как null, не отсутствующий ключ):
  // result.slice(0, null) в JS трактует null как 0 — весь результат обрезался
  // в пустой массив на КАЖДОМ get_transactions без явного limit. != null ловит
  // и undefined, и null.
  if (filter.limit != null) {
    result = result.slice(0, filter.limit);
  }
  return result;
}

export class IndexToolRunner implements ToolRunner {
  async runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult> {
    const filter = args as TransactionFilter;

    switch (tool) {
      case "save_transactions":
        await this.saveTransactions((args.transactions as Transaction[] | undefined) ?? []);
        return {};
      case "get_transactions":
        return { transactions: sortAndLimit(await this.getFilteredTransactions(filter), filter) };
      case "get_summary":
        return await this.getSummary(filter);
      case "get_summary_query": {
        // Отдельное имя тула от дашбордового "get_summary" (см.
        // backend/analytics/index_analytics.py) — агентский запрос с
        // group_by/metric, args нестандартно вложены ({filter, query}), а не
        // плоский TransactionFilter, как у остальных тулов.
        const nestedFilter = (args.filter as TransactionFilter | undefined) ?? {};
        const query = (args.query as SummaryQuery | undefined) ?? { group_by: "none", metric: "sum" };
        return await this.getSummaryQuery(nestedFilter, query);
      }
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

  private async getSummaryQuery(filter: TransactionFilter, query: SummaryQuery): Promise<ToolResult> {
    // Тот же дефолт на completed, что и у дашбордового getSummary (см. его
    // комментарий выше) — если статус не задан явно (ни status, ни statuses).
    const effectiveFilter: TransactionFilter =
      filter.status || filter.statuses ? filter : { ...filter, status: "completed" };

    const values: Record<string, number> = {};
    const add = (key: string, amount: number) => {
      values[key] = (values[key] ?? 0) + amount;
    };

    for (const transaction of await this.getFilteredTransactions(effectiveFilter)) {
      const amount = query.metric === "count" ? 1 : transaction.amount;

      switch (query.group_by) {
        case "category":
          add(transaction.category, amount);
          break;
        case "month":
          add(transaction.date.slice(0, 7), amount);
          break;
        case "merchant":
          add(transaction.merchant ?? "—", amount);
          break;
        case "label":
          if (transaction.labels.length === 0) {
            add("—", amount);
          } else {
            for (const label of transaction.labels) add(label, amount);
          }
          break;
        default:
          add("total", amount);
      }
    }

    return { group_by: query.group_by, metric: query.metric, values };
  }
}
