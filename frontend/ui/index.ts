import type { ChatSessionStore } from "../storage/chat-session-store";
import type { Gateway, Label, SummaryResult, Transaction } from "./gateway";
import { categoryText, escapeHtml, formatDate, formatMoney, LABEL_TEXT, STATUS_TEXT } from "./format";

function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} не найден в разметке`);
  return el as T;
}

export async function initUi(gateway: Gateway, chatSession: ChatSessionStore): Promise<void> {
  const fileInput = byId<HTMLInputElement>("file-input");
  const anotherButton = byId<HTMLButtonElement>("another-button");
  const chatForm = byId<HTMLFormElement>("chat-form");
  const chatInput = byId<HTMLInputElement>("chat-input");

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    const transactions = await gateway.importStatement(file);
    await showDashboard(transactions, { isNewImport: true });
  });

  anotherButton.addEventListener("click", () => {
    showUpload();
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = chatInput.value.trim();
    if (!question) return;
    chatInput.value = "";
    appendChatMessage("user", question);
    const answer = await gateway.askChat(question);
    appendChatMessage("answer", answer);
  });

  function showUpload(): void {
    byId("upload").hidden = false;
    byId("dashboard").hidden = true;
  }

  async function showDashboard(transactions: Transaction[], options: { isNewImport: boolean }): Promise<void> {
    byId("upload").hidden = true;
    byId("dashboard").hidden = false;

    // Новая выписка — чат начинается с чистого листа (chatSession.clear() уже
    // вызван в gateway.importStatement()). Обычная же загрузка страницы (та же
    // выписка ещё жива) — восстанавливаем лог вместо того, чтобы его стереть.
    const log = byId("chat-log");
    log.innerHTML = "";
    if (!options.isNewImport) {
      for (const message of chatSession.loadMessages()) {
        renderChatMessage(message.kind, message.text);
      }
    }

    byId("file-summary").textContent = `${transactions.length} операций`;

    const summary = await gateway.getSummary();
    renderTiles(transactions, summary);
    renderBars("category-bars", summary.byCategory, categoryText);
    renderBars("month-bars", summary.byMonth, (month) => month);
    renderLabelList("subscriptions", transactions, "subscription");
    renderLabelList("duplicates", transactions, "duplicate");
    renderLabelList("anomalies", transactions, "anomaly");
    renderTransactionsTable(transactions);
  }

  function renderTiles(transactions: Transaction[], summary: SummaryResult): void {
    const income = transactions.filter((t) => t.amount > 0).reduce((sum, t) => sum + t.amount, 0);
    const expense = transactions.filter((t) => t.amount < 0).reduce((sum, t) => sum + t.amount, 0);
    const categoriesCount = Object.keys(summary.byCategory).length;

    byId("tiles").innerHTML = [
      tile("Пришло", formatMoney(income), "in"),
      tile("Ушло", formatMoney(expense), "out"),
      tile("Категорий", String(categoriesCount)),
    ].join("");
  }

  function tile(label: string, value: string, cls = ""): string {
    return `<div class="tile"><span>${escapeHtml(label)}</span><b class="${cls}">${escapeHtml(value)}</b></div>`;
  }

  function renderBars(containerId: string, data: Record<string, number>, labelFor: (key: string) => string): void {
    const entries = Object.entries(data).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    if (entries.length === 0) {
      byId(containerId).innerHTML = `<p class="muted">Нет данных.</p>`;
      return;
    }
    const max = Math.max(...entries.map(([, value]) => Math.abs(value)));
    byId(containerId).innerHTML = entries
      .map(
        ([key, value]) => `
          <div class="bar-row">
            <div class="bar-top"><span>${escapeHtml(labelFor(key))}</span><span>${formatMoney(value)}</span></div>
            <div class="bar-track"><span style="width:${Math.max(1, (Math.abs(value) / max) * 100)}%"></span></div>
          </div>`,
      )
      .join("");
  }

  function renderLabelList(containerId: string, transactions: Transaction[], label: Label): void {
    const matching = transactions.filter((t) => t.labels.includes(label));
    if (matching.length === 0) {
      byId(containerId).innerHTML = `<p class="muted">Ничего не найдено.</p>`;
      return;
    }
    byId(containerId).innerHTML = matching
      .map(
        (t) => `
          <div class="bar-row">
            <div class="bar-top">
              <span>${escapeHtml(t.merchant ?? t.description)}</span>
              <span>${formatMoney(t.amount, t.currency)}</span>
            </div>
            <div class="muted">${formatDate(t.date)} · ${escapeHtml(LABEL_TEXT[label])}</div>
          </div>`,
      )
      .join("");
  }

  function renderTransactionsTable(transactions: Transaction[]): void {
    const rows = transactions
      .slice()
      .sort((a, b) => (a.date < b.date ? 1 : -1))
      .map(
        (t) => `
          <tr>
            <td>${formatDate(t.date)}</td>
            <td>${escapeHtml(t.merchant ?? t.description)}</td>
            <td>${escapeHtml(categoryText(t.category))}</td>
            <td>${escapeHtml(STATUS_TEXT[t.status])}</td>
            <td class="${t.amount > 0 ? "in" : "out"}">${formatMoney(t.amount, t.currency)}</td>
          </tr>`,
      )
      .join("");

    byId("transactions").innerHTML = `
      <table>
        <thead><tr><th>Дата</th><th>Операция</th><th>Категория</th><th>Статус</th><th>Сумма</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  function renderChatMessage(kind: "user" | "answer", text: string): void {
    const log = byId("chat-log");
    const message = document.createElement("div");
    message.className = `msg ${kind}`;
    message.textContent = text;
    log.appendChild(message);
    log.scrollTop = log.scrollHeight;
  }

  function appendChatMessage(kind: "user" | "answer", text: string): void {
    renderChatMessage(kind, text);
    chatSession.appendMessage({ kind, text });
  }

  const existing = await gateway.getTransactions();
  if (existing.length > 0) {
    await showDashboard(existing, { isNewImport: false });
  } else {
    showUpload();
  }
}
