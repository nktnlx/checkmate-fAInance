import { categoryText, formatDate, formatMoney, LABEL_TEXT, STATUS_TEXT } from "./format";
import type { ChatStep, Label, SummaryQuery, TransactionFilter } from "./gateway";

export interface StepView {
  title: string;
  lines: string[];
}

const MAX_LINES = 8;
const number = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const month = new Intl.DateTimeFormat("ru-RU", { month: "long", year: "numeric", timeZone: "UTC" });

const GROUP_TEXT: Record<SummaryQuery["group_by"], string> = {
  category: " по категориям",
  month: " по месяцам",
  merchant: " по продавцам",
  label: " по меткам",
  none: "",
};

function filterText(filter: TransactionFilter, defaultStatus: string): string[] {
  const parts: string[] = [];
  if (filter.direction) parts.push(filter.direction === "expense" ? "расходы" : "поступления");
  if (filter.category) parts.push(categoryText(filter.category));
  if (filter.merchant) parts.push(`продавец «${filter.merchant}»`);
  if (filter.label) parts.push(`метка «${LABEL_TEXT[filter.label] ?? filter.label}»`);
  if (filter.dateFrom && filter.dateTo) {
    parts.push(`${formatDate(filter.dateFrom)}–${formatDate(filter.dateTo)}`);
  } else if (filter.dateFrom) {
    parts.push(`с ${formatDate(filter.dateFrom)}`);
  } else if (filter.dateTo) {
    parts.push(`по ${formatDate(filter.dateTo)}`);
  }
  const statuses = filter.statuses?.length ? filter.statuses : filter.status ? [filter.status] : [];
  parts.push(
    statuses.length > 0
      ? `статус: ${statuses.map((status) => (STATUS_TEXT[status] ?? status).toLowerCase()).join(", ")}`
      : defaultStatus,
  );
  if (filter.limit) parts.push(`не больше ${filter.limit}`);
  return parts;
}

function groupText(groupBy: SummaryQuery["group_by"], key: string): string {
  if (groupBy === "category") return categoryText(key);
  if (groupBy === "label") return LABEL_TEXT[key as Label] ?? key;
  if (groupBy === "month" && /^\d{4}-\d{2}$/.test(key)) return month.format(new Date(`${key}-01T00:00:00Z`));
  return groupBy === "none" ? "Итого" : key;
}

function limited(lines: string[]): string[] {
  if (lines.length <= MAX_LINES) return lines;
  return [...lines.slice(0, MAX_LINES), `…и ещё ${lines.length - MAX_LINES}`];
}

// Человекочитаемое описание шага. Возвращает обычный текст, а не HTML: внутри
// могут быть названия из выписки, поэтому вставлять его нужно через textContent.
export function describeStep(step: ChatStep): StepView {
  switch (step.tool) {
    case "get_transactions":
      return {
        title: ["Список операций", ...filterText(step.args.filter, "все статусы")].join(" · "),
        lines: [`Найдено операций: ${step.result.count}`],
      };
    case "get_summary": {
      const { group_by: groupBy, metric } = step.args.query;
      const title = `${metric === "count" ? "Количество операций" : "Сумма операций"}${GROUP_TEXT[groupBy]}`;
      // Месяцы — по порядку, остальное — от крупных к мелким, чтобы под «и ещё N» не ушло главное.
      const entries = Object.entries(step.result).sort(([keyA, a], [keyB, b]) =>
        groupBy === "month" ? keyA.localeCompare(keyB) : Math.abs(b) - Math.abs(a),
      );
      const lines = entries.map(
        ([key, value]) =>
          `${groupText(groupBy, key)}: ${metric === "count" ? number.format(value) : formatMoney(value)}`,
      );
      return {
        title: [title, ...filterText(step.args.filter, "только проведённые")].join(" · "),
        lines: lines.length > 0 ? limited(lines) : ["Подходящих операций нет"],
      };
    }
    case "calculate":
      return {
        title: "Вычисление",
        lines: step.args.expressions.map((expression) => `${expression} = ${number.format(step.result[expression])}`),
      };
  }
}

export function renderSteps(steps: ChatStep[] | null | undefined): HTMLElement | null {
  if (!steps) return null;

  if (steps.length === 0) {
    const note = document.createElement("p");
    note.className = "answer-steps-note";
    note.textContent = "По данным из предыдущих ответов";
    return note;
  }

  const details = document.createElement("details");
  details.className = "answer-steps";
  const summary = document.createElement("summary");
  summary.textContent = "Как посчитано";
  const list = document.createElement("ol");
  for (const step of steps) {
    const { title, lines } = describeStep(step);
    const item = document.createElement("li");
    const heading = document.createElement("strong");
    heading.textContent = title;
    item.append(heading);
    for (const line of lines) {
      const row = document.createElement("div");
      row.textContent = line;
      item.append(row);
    }
    list.append(item);
  }
  details.append(summary, list);
  return details;
}
