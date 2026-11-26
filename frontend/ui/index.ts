import type { Gateway } from "./gateway";

export function initUi(gateway: Gateway): void {
  // TODO: экран загрузки, дашборд (категории/динамика/подписки/дубли/аномалии), чат UI
  // TODO: при старте — gateway.getTransactions() (данные из прошлого импорта, если есть)
  // TODO: после импорта — gateway.importStatement / getSummary / getLabeled / askChat
  void gateway;
}
