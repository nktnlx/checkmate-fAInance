import type { Label, Status } from "./gateway";

const money = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });

export function formatMoney(amount: number, currency = "RUB"): string {
  const symbol = currency === "RUB" ? "₽" : currency;
  const sign = amount < 0 ? "−" : "+";
  return `${sign}${money.format(Math.abs(amount))} ${symbol}`;
}

export function formatDate(date: string): string {
  const [year, month, day] = date.split("-");
  return `${day}.${month}.${year}`;
}

export function escapeHtml(value: string): string {
  return value.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c);
}

export const CATEGORY_TEXT: Record<string, string> = {
  groceries: "Продукты",
  transport: "Транспорт",
  entertainment: "Развлечения",
  utilities: "Коммуналка",
  health: "Здоровье",
  other: "Другое",
};

export const LABEL_TEXT: Record<Label, string> = {
  subscription: "Подписка",
  recurring: "Регулярный платёж",
  duplicate: "Возможный дубль",
  anomaly: "Аномалия",
};

export const STATUS_TEXT: Record<Status, string> = {
  completed: "Проведена",
  pending: "В обработке",
  failed: "Отклонена",
  reversed: "Отменена",
};

export function categoryText(category: string): string {
  return CATEGORY_TEXT[category] ?? category;
}
