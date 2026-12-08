import type { ChatSessionStore } from "../storage/chat-session-store";
import type { Gateway, Label, SummaryResult, Transaction } from "./gateway";
import {
  categoryText,
  escapeHtml,
  formatDate,
  formatMoney,
  LABEL_TEXT,
  STATUS_TEXT,
} from "./format";

function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} не найден в разметке`);
  return el as T;
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : "Неизвестная ошибка";
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export async function initUi(gateway: Gateway, chatSession: ChatSessionStore): Promise<void> {
  const fileInput = byId<HTMLInputElement>("file-input");
  const dropzone = byId<HTMLLabelElement>("dropzone");
  const uploadScreen = byId<HTMLElement>("upload");
  const dashboard = byId<HTMLElement>("dashboard");
  const chatForm = byId<HTMLFormElement>("chat-form");
  const chatInput = byId<HTMLTextAreaElement>("chat-input");
  const chatSubmit = byId<HTMLButtonElement>("chat-submit");
  const chatExamples = byId<HTMLElement>("chat-examples");
  const chatLog = byId<HTMLElement>("chat-log");
  const chatStatus = byId<HTMLElement>("chat-status");
  let isImporting = false;
  let isAsking = false;

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) void importFile(file);
  });

  for (const eventName of ["dragenter", "dragover"] as const) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (!isImporting) dropzone.classList.add("is-dragover");
    });
  }

  for (const eventName of ["dragleave", "drop"] as const) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  }

  dropzone.addEventListener("drop", (event) => {
    if (isImporting) return;
    const file = (event as DragEvent).dataTransfer?.files[0];
    if (file) void importFile(file);
  });

  const anotherButton = byId<HTMLButtonElement>("another-button");
  const anotherConfirm = byId<HTMLElement>("another-confirm");

  function setAnotherConfirmOpen(open: boolean): void {
    anotherConfirm.hidden = !open;
    anotherButton.setAttribute("aria-expanded", String(open));
  }

  anotherButton.addEventListener("click", (event) => {
    event.stopPropagation();
    setAnotherConfirmOpen(anotherConfirm.hidden);
  });

  document.addEventListener("click", (event) => {
    if (!anotherConfirm.hidden && !anotherConfirm.contains(event.target as Node)) {
      setAnotherConfirmOpen(false);
    }
  });

  byId<HTMLButtonElement>("another-confirm-no").addEventListener("click", () => {
    setAnotherConfirmOpen(false);
  });

  const anotherConfirmYes = byId<HTMLButtonElement>("another-confirm-yes");
  let isClearing = false;

  anotherConfirmYes.addEventListener("click", () => {
    if (isClearing) return;
    isClearing = true;
    setAnotherConfirmOpen(false);
    void (async () => {
      try {
        await gateway.clearStatement();
        showUpload("Текущая выписка очищена. Загрузите новую, чтобы продолжить.");
      } finally {
        isClearing = false;
      }
    })();
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    void askQuestion(chatInput.value.trim());
  });

  chatExamples.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const button = target.closest<HTMLButtonElement>("[data-question]");
    if (button) void askQuestion(button.dataset.question ?? "");
  });

  function setUploadStatus(message: string, isError = false): void {
    const status = byId<HTMLElement>("upload-status");
    status.textContent = message;
    status.classList.toggle("is-error", isError);
  }

  function showUpload(message = ""): void {
    uploadScreen.hidden = false;
    dashboard.hidden = true;
    setUploadStatus(message);
    fileInput.disabled = isImporting;
    uploadScreen.setAttribute("aria-busy", String(isImporting));
  }

  async function importFile(file: File): Promise<void> {
    const extension = file.name.split(".").pop()?.toLowerCase();
    if (extension !== "csv" && extension !== "pdf") {
      setUploadStatus("Выберите файл в формате CSV или PDF.", true);
      return;
    }

    isImporting = true;
    fileInput.disabled = true;
    uploadScreen.setAttribute("aria-busy", "true");
    setUploadStatus("Обрабатываем выписку…");

    try {
      const transactions = await gateway.importStatement(file);
      await showDashboard(transactions, true);
    } catch (error) {
      setUploadStatus(`Не удалось обработать выписку: ${errorText(error)}`, true);
    } finally {
      isImporting = false;
      fileInput.disabled = false;
      uploadScreen.setAttribute("aria-busy", "false");
    }
  }

  async function showDashboard(transactions: Transaction[], isNewImport: boolean): Promise<void> {
    uploadScreen.hidden = true;
    dashboard.hidden = false;
    byId<HTMLElement>("dashboard-status").textContent = "";
    byId<HTMLElement>("file-summary").textContent =
      `${transactions.length} ${pluralize(transactions.length, "операция", "операции", "операций")}`;

    chatLog.replaceChildren();
    const messages = isNewImport ? [] : chatSession.loadMessages();
    let previousQuestion = "";
    for (const message of messages) {
      if (message.kind === "user") {
        renderChatMessage("user", message.text);
        previousQuestion = message.text;
      } else {
        renderChatMessage("answer", message.text, previousQuestion);
        previousQuestion = "";
      }
    }
    chatExamples.hidden = messages.length > 0;
    renderTransactionsTable(transactions);
    renderSignalList("subscriptions", "subscriptions-count", transactions, ["subscription", "recurring"]);
    renderSignalList("duplicates", "duplicates-count", transactions, ["duplicate"]);
    renderSignalList("anomalies", "anomalies-count", transactions, ["anomaly"]);
    renderTiles(transactions);

    const status = byId<HTMLElement>("dashboard-status");
    status.classList.remove("is-error");
    try {
      const summary = await gateway.getSummary();
      renderBars("category-bars", summary.byCategory, categoryText, "descending");
      renderBars("month-bars", summary.byMonth, formatMonth, "ascending");
    } catch (error) {
      status.textContent = `Не удалось загрузить сводку: ${errorText(error)}`;
      status.classList.add("is-error");
    }
  }

  function renderTiles(transactions: Transaction[]): void {
    const completed = transactions.filter((transaction) => transaction.status === "completed");
    const currency = completed[0]?.currency ?? "RUB";
    const income = completed
      .filter((transaction) => transaction.amount > 0)
      .reduce((sum, transaction) => sum + transaction.amount, 0);
    const expenses = completed
      .filter((transaction) => transaction.amount < 0)
      .reduce((sum, transaction) => sum + Math.abs(transaction.amount), 0);

    byId<HTMLElement>("income-total").textContent = formatMoney(income, currency);
    byId<HTMLElement>("expense-total").textContent = formatMoney(-expenses, currency);
    byId<HTMLElement>("transaction-total").textContent = String(transactions.length);
  }

  function renderBars(
    containerId: string,
    data: Record<string, number>,
    labelFor: (key: string) => string,
    order: "ascending" | "descending",
  ): void {
    const entries = Object.entries(data).filter(([, value]) => Number.isFinite(value));
    entries.sort((a, b) => {
      if (order === "ascending") return a[0].localeCompare(b[0]);
      return Math.abs(b[1]) - Math.abs(a[1]);
    });

    const container = byId<HTMLElement>(containerId);
    if (entries.length === 0) {
      container.innerHTML = `<p class="muted">Пока нет данных для отображения.</p>`;
      return;
    }

    const max = Math.max(...entries.map(([, value]) => Math.abs(value)));
    container.innerHTML = entries
      .map(([key, value]) => {
        const width = max > 0 ? Math.max(2, (Math.abs(value) / max) * 100) : 0;
        const fillClass = value < 0 ? "bar-fill negative" : "bar-fill";
        return `
          <div class="bar-row">
            <div class="bar-top">
              <span class="bar-label">${escapeHtml(labelFor(key))}</span>
              <span class="bar-value">${escapeHtml(formatMoney(value))}</span>
            </div>
            <div class="bar-track" aria-hidden="true">
              <div class="${fillClass}" style="width:${width}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderSignalList(
    containerId: string,
    countId: string,
    transactions: Transaction[],
    labels: Label[],
  ): void {
    const matches = transactions
      .filter((transaction) => labels.some((label) => transaction.labels.includes(label)))
      .sort((a, b) => b.date.localeCompare(a.date));
    byId<HTMLElement>(countId).textContent = String(matches.length);

    const container = byId<HTMLElement>(containerId);
    if (matches.length === 0) {
      container.innerHTML = `<p class="muted">Ничего не найдено.</p>`;
      return;
    }

    container.innerHTML = matches
      .map((transaction) => {
        const labelText = labels
          .filter((label) => transaction.labels.includes(label))
          .map((label) => LABEL_TEXT[label])
          .join(" · ");
        return `
          <article class="signal-row">
            <div class="signal-main">
              <span class="signal-merchant">${escapeHtml(transaction.merchant ?? transaction.description)}</span>
              <span class="signal-amount">${escapeHtml(formatMoney(transaction.amount, transaction.currency))}</span>
            </div>
            <div class="signal-detail">
              ${escapeHtml(formatDate(transaction.date))} · ${escapeHtml(labelText)}
            </div>
          </article>`;
      })
      .join("");
  }

  function renderTransactionsTable(transactions: Transaction[]): void {
    byId<HTMLElement>("table-count").textContent =
      `${transactions.length} ${pluralize(transactions.length, "строка", "строки", "строк")}`;
    if (transactions.length === 0) {
      byId<HTMLElement>("transactions").innerHTML =
        `<p class="muted">В выписке пока нет операций.</p>`;
      return;
    }

    const rows = [...transactions]
      .sort((a, b) => b.date.localeCompare(a.date))
      .map((transaction) => {
        const amountClass = transaction.amount > 0 ? "income" : "expense";
        return `
          <tr>
            <td>${escapeHtml(formatDate(transaction.date))}</td>
            <td title="${escapeHtml(transaction.description)}">
              ${escapeHtml(transaction.merchant ?? transaction.description)}
            </td>
            <td>${escapeHtml(categoryText(transaction.category))}</td>
            <td><span class="status-pill ${escapeHtml(transaction.status)}">${escapeHtml(STATUS_TEXT[transaction.status])}</span></td>
            <td class="amount-cell ${amountClass}">${escapeHtml(formatMoney(transaction.amount, transaction.currency))}</td>
          </tr>`;
      })
      .join("");

    byId<HTMLElement>("transactions").innerHTML = `
      <table>
        <thead>
          <tr><th>Дата</th><th>Операция</th><th>Категория</th><th>Статус</th><th>Сумма</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  function renderChatMessage(kind: "user" | "answer", text: string, question = ""): void {
    const message = document.createElement("div");
    message.className = `msg ${kind}`;
    if (kind === "answer" && question) {
      const query = document.createElement("div");
      query.className = "query-used";
      const label = document.createElement("strong");
      label.textContent = "Ваш запрос";
      const content = document.createElement("span");
      content.textContent = question;
      query.append(label, content);
      message.append(query);
    }
    const content = document.createElement("div");
    content.textContent = text;
    message.append(content);
    chatLog.append(message);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function appendChatMessage(kind: "user" | "answer", text: string): void {
    renderChatMessage(kind, text);
    chatSession.appendMessage({ kind, text });
  }

  async function askQuestion(question: string): Promise<void> {
    if (!question || isAsking) return;

    isAsking = true;
    chatInput.value = "";
    chatInput.disabled = true;
    chatSubmit.disabled = true;
    chatExamples.hidden = true;
    chatStatus.classList.remove("is-error");
    chatStatus.textContent = "Сверяю операции…";
    appendChatMessage("user", question);

    const pending = document.createElement("div");
    pending.className = "msg answer";
    pending.textContent = "Проверяю выписку…";
    chatLog.append(pending);
    chatLog.scrollTop = chatLog.scrollHeight;

    try {
      const answer = await gateway.askChat(question);
      if (!answer.trim()) throw new Error("Агент вернул пустой ответ.");
      pending.remove();
      renderChatMessage("answer", answer, question);
      chatSession.appendMessage({ kind: "answer", text: answer });
      chatStatus.textContent = "";
    } catch (error) {
      pending.remove();
      // Вопрос оборван сменой выписки (Gateway.clearStatement) — он больше не
      // относится к текущему экрану: не показываем по нему ошибку и не
      // оставляем статус "Сверяю операции…" висеть поверх уже новой выписки.
      if (isAbortError(error)) {
        chatStatus.textContent = "";
        return;
      }
      chatStatus.textContent = `Не удалось получить ответ: ${errorText(error)}`;
      chatStatus.classList.add("is-error");
      chatInput.value = question;
    } finally {
      isAsking = false;
      chatInput.disabled = false;
      chatSubmit.disabled = false;
      chatInput.focus();
    }
  }

  function pluralize(count: number, one: string, few: string, many: string): string {
    const remainder100 = count % 100;
    const remainder10 = count % 10;
    if (remainder100 >= 11 && remainder100 <= 14) return many;
    if (remainder10 === 1) return one;
    if (remainder10 >= 2 && remainder10 <= 4) return few;
    return many;
  }

  function formatMonth(month: string): string {
    const match = /^(\d{4})-(\d{2})$/.exec(month);
    if (!match) return month;
    const date = new Date(Number(match[1]), Number(match[2]) - 1, 1);
    return new Intl.DateTimeFormat("ru-RU", { month: "long", year: "numeric" }).format(date);
  }

  try {
    const existing = await gateway.getTransactions();
    if (existing.length > 0) {
      await showDashboard(existing, false);
    } else {
      showUpload();
    }
  } catch (error) {
    showUpload(`Не удалось восстановить выписку: ${errorText(error)}`);
    byId<HTMLElement>("upload-status").classList.add("is-error");
  }
}
