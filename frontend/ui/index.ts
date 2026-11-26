import type { Gateway } from "./gateway";

export function initUi(gateway: Gateway): void {
  // TODO: экран загрузки, дашборд (категории/динамика/подписки/дубли/аномалии), чат UI
  // TODO: при старте — gateway.getTransactions() (данные из прошлого импорта, если есть)
  // TODO: после импорта — gateway.importStatement / getSummary(filter) / askChat
  // TODO: подписки/дубли/аномалии — gateway.getTransactions({ label }) либо фильтрация
  // уже загруженного списка на месте (метки проставлены при импорте)
  void gateway;
}
