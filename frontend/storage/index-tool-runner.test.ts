import { describe, expect, it } from "vitest";

import type { Transaction, TransactionFilter } from "../ui/gateway";
import { matchesFilter, sortAndLimit } from "./index-tool-runner";

function tx(overrides: Partial<Transaction> & Pick<Transaction, "id" | "amount">): Transaction {
  return {
    date: "2026-01-01",
    description: "",
    merchant: "Мерчант",
    currency: "RUB",
    mcc: null,
    category: "other",
    status: "completed",
    labels: [],
    ...overrides,
  };
}

const rows: Transaction[] = [
  tx({ id: "salary", amount: 72000, date: "2026-01-05", category: "other" }),
  tx({ id: "groceries-1", amount: -3340.07, date: "2026-01-06", category: "groceries" }),
  tx({ id: "groceries-2", amount: -1200, date: "2026-01-15", category: "groceries", merchant: "Пятёрочка" }),
  tx({ id: "anomaly", amount: -45000, date: "2026-01-20", category: "other", labels: ["anomaly"] }),
  tx({ id: "small-expense", amount: -46, date: "2026-01-22", category: "transport" }),
  tx({ id: "pending", amount: -530, date: "2026-02-02", category: "groceries", status: "pending" }),
  tx({ id: "failed", amount: -2390, date: "2026-01-24", category: "other", status: "failed" }),
];

describe("matchesFilter", () => {
  it("фильтрует по category/label/merchant/датам как обычно", () => {
    expect(matchesFilter(rows[1], { category: "groceries" })).toBe(true);
    expect(matchesFilter(rows[1], { category: "transport" })).toBe(false);
    expect(matchesFilter(rows[3], { label: "anomaly" })).toBe(true);
    expect(matchesFilter(rows[3], { label: "subscription" })).toBe(false);
    expect(matchesFilter(rows[2], { merchant: "Пятёрочка" })).toBe(true);
    expect(matchesFilter(rows[0], { dateFrom: "2026-01-10" })).toBe(false);
    expect(matchesFilter(rows[0], { dateTo: "2026-01-10" })).toBe(true);
  });

  it("direction=income/expense фильтрует по знаку amount", () => {
    expect(matchesFilter(rows[0], { direction: "income" })).toBe(true);
    expect(matchesFilter(rows[0], { direction: "expense" })).toBe(false);
    expect(matchesFilter(rows[1], { direction: "expense" })).toBe(true);
    expect(matchesFilter(rows[1], { direction: "income" })).toBe(false);
  });

  it("statuses (multi-value) перекрывает одиночный status, если задан", () => {
    const filter: TransactionFilter = { status: "completed", statuses: ["pending", "failed"] };
    expect(matchesFilter(rows[5], filter)).toBe(true); // pending
    expect(matchesFilter(rows[1], filter)).toBe(false); // completed, не в statuses
  });
});

describe("sortAndLimit", () => {
  it("без order_by возвращает порядок как есть, limit обрезает с начала", () => {
    expect(sortAndLimit(rows, { limit: 2 })).toEqual(rows.slice(0, 2));
  });

  it("order_by=date сортирует по возрастанию/убыванию", () => {
    const asc = sortAndLimit(rows, { order_by: "date", order_dir: "asc" });
    expect(asc.map((r) => r.id)).toEqual([
      "salary",
      "groceries-1",
      "groceries-2",
      "anomaly",
      "small-expense",
      "failed",
      "pending",
    ]);
    const desc = sortAndLimit(rows, { order_by: "date", order_dir: "desc" });
    expect(desc[0].id).toBe("pending");
  });

  // Живая находка: бэкенд всегда шлёт весь TransactionFilter явно — неустановленные
  // поля как null, а не отсутствующий ключ (model_dump на pydantic-модели). Проверка
  // `filter.limit !== undefined` истинна и для null — result.slice(0, null) в JS
  // трактует null как 0, обрезая результат в пустой массив на КАЖДОМ get_transactions
  // без явного limit (ровно так ломался "покажи список моих подписок").
  it("limit: null (а не отсутствующее поле) не обрезает результат в пустой массив", () => {
    const filter: TransactionFilter = {
      label: "subscription",
      category: null as unknown as undefined,
      order_by: null as unknown as undefined,
      limit: null as unknown as undefined,
    };
    expect(sortAndLimit(rows, filter)).toEqual(rows);
  });

  // Регрессия на находку: "самая дорогая покупка" — это direction=expense (все
  // amount < 0) плюс order_by=amount. Числовое "desc" (по убыванию значения)
  // среди отрицательных чисел даёт число БЛИЖЕ К НУЛЮ первым — то есть самую
  // МЕЛКУЮ трату, а не самую крупную. sortAndLimit делает ровно то, что от неё
  // просят (плоскую числовую сортировку) — ловушка в том, какой order_dir для
  // этого выбирает модель/системный промпт, а не в этой функции. Тест фиксирует
  // оба случая, чтобы это не всплыло неожиданностью при следующем рефакторинге.
  it("order_dir=desc по amount среди расходов даёт САМУЮ МЕЛКУЮ трату, а не самую крупную (ловушка знака)", () => {
    const expenses = rows.filter((r) => matchesFilter(r, { direction: "expense" }));
    const result = sortAndLimit(expenses, { order_by: "amount", order_dir: "desc", limit: 1 });
    expect(result[0].id).toBe("small-expense"); // -46, а не -45000
  });

  it("order_dir=asc по amount среди расходов — это то, что реально находит самую крупную трату", () => {
    const expenses = rows.filter((r) => matchesFilter(r, { direction: "expense" }));
    const result = sortAndLimit(expenses, { order_by: "amount", order_dir: "asc", limit: 1 });
    expect(result[0].id).toBe("anomaly"); // -45000
  });

  it("limit ограничивает число результатов после сортировки", () => {
    const result = sortAndLimit(rows, { order_by: "amount", order_dir: "asc", limit: 3 });
    expect(result.map((r) => r.id)).toEqual(["anomaly", "groceries-1", "failed"]);
  });

  // Фикс ловушки знака: amount_abs сортирует по модулю суммы, поэтому
  // order_dir=desc однозначно даёт крупнейшую по модулю операцию первой —
  // независимо от direction/знака, без риска перепутать asc/desc.
  it("order_by=amount_abs + order_dir=desc находит самую крупную операцию по модулю, без ловушки знака", () => {
    const expenses = rows.filter((r) => matchesFilter(r, { direction: "expense" }));
    const result = sortAndLimit(expenses, { order_by: "amount_abs", order_dir: "desc", limit: 1 });
    expect(result[0].id).toBe("anomaly"); // -45000, крупнейшая по модулю трата

    const all = sortAndLimit(rows, { order_by: "amount_abs", order_dir: "desc", limit: 1 });
    expect(all[0].id).toBe("salary"); // +72000 — крупнейшая операция по модулю вообще
  });
});
