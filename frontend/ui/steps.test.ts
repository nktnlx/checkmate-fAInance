// @vitest-environment jsdom
import { describe, expect, it } from "vitest";

import type { ChatStep } from "./gateway";
import { describeStep, renderSteps } from "./steps";

const plain = (value: string) => value.replace(/[\u00a0\u202f]/g, " ");

describe("describeStep", () => {
  it("описывает агрегат: фильтр, статус по умолчанию и группы по-русски", () => {
    const view = describeStep({
      tool: "get_summary",
      args: {
        filter: { direction: "expense", dateFrom: "2026-01-01", dateTo: "2026-01-31" },
        query: { group_by: "category", metric: "sum" },
      },
      result: { groceries: -2200, utilities: -3200 },
    });
    expect(view.title).toBe("Сумма операций по категориям · расходы · 01.01.2026–31.01.2026 · только проведённые");
    expect(view.lines.map(plain)).toEqual(["ЖКХ и связь: −3 200 ₽", "Продукты: −2 200 ₽"]);
  });

  it("явные статусы и количество", () => {
    const view = describeStep({
      tool: "get_summary",
      args: { filter: { statuses: ["failed", "reversed"] }, query: { group_by: "month", metric: "count" } },
      result: { "2026-01": 1 },
    });
    expect(view.title).toBe("Количество операций по месяцам · статус: отклонена, отменена");
    expect(view.lines[0]).toMatch(/^январь 2026.*: 1$/);
  });

  it("для списка операций показывает количество, а не сами операции", () => {
    const view = describeStep({
      tool: "get_transactions",
      args: { filter: { merchant: "Ozon", label: "duplicate" } },
      result: { count: 2 },
    });
    expect(view).toEqual({
      title: "Список операций · продавец «Ozon» · метка «Возможный дубль» · все статусы",
      lines: ["Найдено операций: 2"],
    });
  });

  it("показывает каждое вычисление с результатом", () => {
    const view = describeStep({
      tool: "calculate",
      args: { expressions: ["2200 + 3200", "5400 / 7498 * 100"] },
      result: { "2200 + 3200": 5400, "5400 / 7498 * 100": 72.019205 },
    });
    expect(view.lines.map(plain)).toEqual(["2200 + 3200 = 5 400", "5400 / 7498 * 100 = 72,02"]);
  });

  it("месяцы идут по порядку, а не по сумме", () => {
    const view = describeStep({
      tool: "get_summary",
      args: { filter: {}, query: { group_by: "month", metric: "sum" } },
      result: { "2026-02": -900, "2026-01": -100 },
    });
    expect(view.lines.map((line) => line.split(" ")[0])).toEqual(["январь", "февраль"]);
  });

  it("обрезает длинную разбивку и сообщает о пустой", () => {
    const step = (result: Record<string, number>): ChatStep => ({
      tool: "get_summary",
      args: { filter: {}, query: { group_by: "merchant", metric: "sum" } },
      result,
    });
    const many = Object.fromEntries(Array.from({ length: 12 }, (_, i) => [`Магазин ${i}`, -i]));
    expect(describeStep(step(many)).lines.pop()).toBe("…и ещё 4");
    expect(describeStep(step({})).lines).toEqual(["Подходящих операций нет"]);
  });
});

describe("renderSteps", () => {
  it("отличает отсутствие шагов от ответа по прошлым данным", () => {
    expect(renderSteps(null)).toBeNull();
    expect(renderSteps(undefined)).toBeNull();
    expect(renderSteps([])?.textContent).toBe("По данным из предыдущих ответов");
  });

  it("не исполняет HTML из названий в выписке", () => {
    const block = renderSteps([
      {
        tool: "get_summary",
        args: { filter: { merchant: "<img src=x>" }, query: { group_by: "merchant", metric: "sum" } },
        result: { "<img src=x>": -1 },
      },
    ]);
    expect(block?.querySelector("img")).toBeNull();
    expect(block?.textContent).toContain("<img src=x>");
  });
});
