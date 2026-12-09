import type { Label, Status } from "./gateway";

const money = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });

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
  dining: "Кафе, рестораны и доставка еды",
  clothing: "Одежда и обувь",
  home_goods: "Товары для дома",
  electronics: "Электроника и техника",
  general_retail: "Универсальные магазины",
  marketplaces: "Маркетплейсы",
  transport: "Транспорт",
  travel: "Путешествия",
  housing: "Жильё и аренда",
  utilities: "ЖКХ и связь",
  health: "Здоровье",
  entertainment: "Развлечения",
  online_services: "Онлайн-сервисы",
  salary: "Зарплата",
  other_income: "Другие известные поступления",
  transfers: "Переводы и пополнения",
  cash: "Наличные",
  financial_services: "Финансовые услуги",
  other: "Требует уточнения",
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
