import type { ChatSessionStore } from "../storage/chat-session-store";
import {
  type ChatStep,
  type Gateway,
  type Label,
  StatementRejectedError,
  type SummaryResult,
  type Transaction,
} from "./gateway";
import {
  categoryText,
  escapeHtml,
  formatDate,
  formatMoney,
  LABEL_TEXT,
  STATUS_TEXT,
} from "./format";
import { renderMarkdown } from "./markdown";
import { renderSteps } from "./steps";

function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} не найден в разметке`);
  return el as T;
}

// Пользователю — короткое сообщение без внутренних деталей (пути API, коды ответа),
// сама ошибка — в консоль браузера, чтобы её можно было разобрать.
function reportError(message: string, error: unknown): string {
  console.error(message, error);
  return message;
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
  const chatPanel = byId<HTMLElement>("chat");
  const chatToggle = byId<HTMLButtonElement>("chat-toggle");
  const dashboardLayout = document.querySelector<HTMLElement>(".dashboard-layout");
  let isImporting = false;
  let isAsking = false;
  let currentTransactions: Transaction[] = [];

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

  // Enter отправляет вопрос, Shift+Enter — перенос строки (как в обычных чатах);
  // textarea сама по себе не отправляет форму по Enter, это нужно руками.
  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      chatForm.requestSubmit();
    }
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
      const message = error instanceof StatementRejectedError ? error.message : "Не удалось обработать выписку";
      setUploadStatus(reportError(message, error), true);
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
    byId<HTMLElement>("dashboard-title").textContent =
      `${transactions.length} ${pluralize(transactions.length, "операция", "операции", "операций")}`;

    chatLog.replaceChildren();
    const messages = isNewImport ? [] : chatSession.loadMessages();
    for (const message of messages) {
      renderChatMessage(message.kind, message.text, message.steps);
    }
    chatExamples.hidden = messages.length > 0;

    setChatOpen(false);

    currentTransactions = transactions;
    populateCategoryFilterOptions(transactions);
    resetTableFilters();
    applyTableFilters();
    ensureTransactionsPanelFitsFilters();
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
      status.textContent = reportError("Не удалось загрузить сводку", error);
      status.classList.add("is-error");
    }
    syncChatPanelHeight();
  }

  // Чат по умолчанию свёрнут в зелёную квадратную кнопку-вопрос в углу
  // колонки; разворачивается по клику (ширина колонки и панели анимируются
  // через CSS), сворачивается обратно при каждой новой выписке или по клику
  // на палочку-коллапс в шапке чата.
  chatToggle.addEventListener("click", () => {
    setChatOpen(true);
  });

  byId<HTMLButtonElement>("chat-collapse").addEventListener("click", () => {
    setChatOpen(false);
  });

  function setChatOpen(open: boolean): void {
    chatPanel.classList.toggle("is-open", open);
    dashboardLayout?.classList.toggle("chat-open", open);
    chatToggle.setAttribute("aria-expanded", String(open));
    chatToggle.tabIndex = open ? -1 : 0;
    syncChatPanelHeight();
  }

  // Чат — sticky-колонка рядом с .dashboard-main, но должен быть вровень с
  // верхним рядом (Категории/Динамика): на desktop сдвигаем .chat-panel вниз
  // отступом до уровня .chart-grid (шапка с суммами и кнопкой теперь стоит над
  // сеткой, так что обычно отступ нулевой, но считаем его честно) и подгоняем
  // высоту так, чтобы отступ от нижнего края вьюпорта (на момент открытия,
  // без скролла) был таким же, как зазор между колонками дашборда
  // (.dashboard-layout gap — тот же, что между Помощником и Динамикой).
  // Высота фиксируется в этот момент и дальше не пересчитывается при
  // скролле — только при открытии/закрытии, новой выписке и ресайзе окна.
  // В свёрнутом состоянии (кнопка) высоту не растягиваем — только сдвиг вниз.
  // На узких экранах .chat-panel переходит в обычный поток (CSS), не трогаем.
  // Измеряем отступ сверху временно вернув панель в обычный поток
  // (position: static) — иначе при прокрутке вниз sticky уже "прилип" к верху
  // вьюпорта и его getBoundingClientRect() даёт текущую прилипшую позицию, а
  // не естественную в потоке документа, из-за чего отступ считается неверно.
  function syncChatPanelHeight(): void {
    const chartGrid = document.querySelector<HTMLElement>(".chart-grid");
    const panel = document.querySelector<HTMLElement>(".chat-panel");
    if (!chartGrid || !panel) return;
    if (window.matchMedia("(max-width: 820px)").matches) {
      panel.style.height = "";
      panel.style.marginTop = "";
      return;
    }
    panel.style.position = "static";
    panel.style.marginTop = "0px";
    const offset = chartGrid.getBoundingClientRect().top - panel.getBoundingClientRect().top;
    panel.style.position = "";
    panel.style.marginTop = `${Math.max(0, offset)}px`;

    if (!panel.classList.contains("is-open")) {
      panel.style.height = "";
      return;
    }

    // Высота должна зависеть от отступа сверху "как если бы страница не была
    // проскролена", а не от текущей (возможно, уже прилипшей к top: 18px)
    // позиции панели — иначе при открытии после прокрутки вниз высота
    // получается многократно больше нужной. .chart-grid не sticky, поэтому
    // его текущий rect.top + scrollY — величина, не зависящая от прокрутки
    // (абсолютное положение в документе), а natural top панели всегда равен
    // natural top .chart-grid (см. marginTop выше).
    const naturalTop = chartGrid.getBoundingClientRect().top + window.scrollY;
    const gap = dashboardLayout ? parseFloat(getComputedStyle(dashboardLayout).columnGap) || 18 : 18;
    panel.style.height = `${Math.max(0, window.innerHeight - naturalTop - gap)}px`;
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

    const incomeEl = byId<HTMLElement>("income-total");
    const expenseEl = byId<HTMLElement>("expense-total");
    incomeEl.textContent = formatMoney(income, currency);
    expenseEl.textContent = formatMoney(-expenses, currency);
    fitSummaryFont();
  }

  // Обе суммы (доходы / расходы) показываются в одну строку стандартным размером
  // шрифта (--summary-size в style.css). Если вместе с разделителем они в строку не
  // помещаются (крупные или мультивалютные выписки), уменьшаем шрифт обеих сумм
  // одинаково (--summary-fit), пока строка не влезет целиком — не переносим, не
  // сжимаем и не обрезаем: с финансовой цифрой лучше помельче, но целиком, со знаком
  // валюты.
  function fitSummaryFont(): void {
    const row = document.querySelector<HTMLElement>(".summary-row");
    const figure = document.getElementById("income-total");
    if (!row || !figure || row.clientWidth === 0) return; // дашборд скрыт — мерить нечего

    const apply = (value: string | null): void => {
      if (value === null) row.style.removeProperty("--summary-fit");
      else row.style.setProperty("--summary-fit", value);
    };

    apply(null);
    if (row.scrollWidth <= row.clientWidth) return;

    // Ширина текста почти линейна по размеру шрифта: одним пропорциональным шагом
    // попадаем рядом с ответом, затем добираем до точного.
    let size = Math.floor(parseFloat(getComputedStyle(figure).fontSize) * (row.clientWidth / row.scrollWidth));
    const minSize = 12;
    apply(`${size}px`);
    while (row.scrollWidth > row.clientWidth && size > minSize) {
      size -= 1;
      apply(`${size}px`);
    }
  }

  // Доступная ширина строки меняется не только при ресайзе окна (полоса прокрутки
  // после отрисовки таблицы, открытие панели чата, подгрузка шрифта) — поэтому
  // следим за самим блоком, а не только за window.resize.
  const summaryBlock = document.querySelector(".summary-highlights");
  if (summaryBlock) new ResizeObserver(fitSummaryFont).observe(summaryBlock);
  window.addEventListener("resize", () => {
    fitSummaryFont();
    syncChatPanelHeight();
  });
  void document.fonts?.ready.then(fitSummaryFont);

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
    const tbody = byId<HTMLElement>("transactions-body");
    if (transactions.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">Операции не найдены.</td></tr>`;
      return;
    }

    tbody.innerHTML = [...transactions]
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
  }

  // --- Фильтры таблицы операций ---------------------------------------- //
  // Выпадающие окна из заголовков столбцов (а не отдельная панель над
  // таблицей): категория/статус — чеклист с опцией "выбрать всё" по
  // умолчанию, дата/сумма — диапазон с явными Применить/Сбросить (не
  // фильтруем на каждое нажатие клавиши). thead/попапы статичны в разметке
  // (не перерисовываются), перерисовывается только tbody — иначе открытые
  // попапы и состояние чекбоксов терялись бы на каждое изменение фильтра.

  const ALL_STATUSES = ["completed", "pending", "failed", "reversed"];
  let allCategories: string[] = [];
  let selectedCategories = new Set<string>();
  let selectedStatuses = new Set<string>(ALL_STATUSES);
  let dateFilter: { from: string; to: string } | null = null;
  let amountFilter: { min: number | null; max: number | null } | null = null;

  function setFilterActive(key: string, active: boolean): void {
    document
      .querySelector<HTMLButtonElement>(`.th-filter-trigger[data-filter="${key}"]`)
      ?.classList.toggle("is-active", active);
  }

  function populateCategoryFilterOptions(transactions: Transaction[]): void {
    allCategories = Array.from(new Set(transactions.map((transaction) => transaction.category))).sort((a, b) =>
      categoryText(a).localeCompare(categoryText(b), "ru"),
    );
    selectedCategories = new Set(allCategories);
    byId<HTMLInputElement>("filter-category-all").checked = true;
    byId<HTMLElement>("filter-category-list").innerHTML = allCategories
      .map(
        (category) =>
          `<label class="filter-check"><input type="checkbox" class="filter-category-item" value="${escapeHtml(category)}" checked /><span>${escapeHtml(categoryText(category))}</span></label>`,
      )
      .join("");
    setFilterActive("category", false);
  }

  // Попап чеклиста (особенно категория — список зависит от данных выписки)
  // позиционируется absolute внутри .filterable-th и может оказаться выше
  // панели, если в таблице 0 строк (например, всё отфильтровано) — тогда
  // panel.height ~= высоте шапки + 1 строки "не найдено", меньше попапа.
  // Меряем реальную отрисованную высоту самого высокого чеклиста (а не
  // захардкоженное число — список категорий у разных выписок разный) и
  // задаём .transactions-panel этот min-height с небольшим запасом.
  function ensureTransactionsPanelFitsFilters(): void {
    const panel = document.querySelector<HTMLElement>(".transactions-panel");
    if (!panel) return;
    const panelTop = panel.getBoundingClientRect().top;

    let maxBottom = 0;
    for (const key of ["category", "status"]) {
      const trigger = filterTriggers.find((t) => t.dataset.filter === key);
      const popover = filterPopovers.get(key);
      if (!trigger || !popover) continue;
      const wasHidden = popover.hidden;
      popover.style.visibility = "hidden";
      positionFilterPopover(trigger, popover);
      maxBottom = Math.max(maxBottom, popover.getBoundingClientRect().bottom);
      popover.hidden = wasHidden;
      popover.style.visibility = "";
    }

    panel.style.minHeight = `${maxBottom - panelTop + 24}px`;
  }

  function resetTableFilters(): void {
    selectedCategories = new Set(allCategories);
    selectedStatuses = new Set(ALL_STATUSES);
    dateFilter = null;
    amountFilter = null;

    byId<HTMLInputElement>("filter-category-all").checked = true;
    for (const item of Array.from(document.querySelectorAll<HTMLInputElement>(".filter-category-item"))) item.checked = true;
    byId<HTMLInputElement>("filter-status-all").checked = true;
    for (const item of Array.from(document.querySelectorAll<HTMLInputElement>(".filter-status-item"))) item.checked = true;
    byId<HTMLInputElement>("filter-date-from").value = "";
    byId<HTMLInputElement>("filter-date-to").value = "";
    byId<HTMLInputElement>("filter-amount-min").value = "";
    byId<HTMLInputElement>("filter-amount-max").value = "";

    for (const key of ["category", "status", "date", "amount"]) setFilterActive(key, false);
  }

  function applyTableFilters(): void {
    const filtered = currentTransactions.filter((transaction) => {
      if (!selectedCategories.has(transaction.category)) return false;
      if (!selectedStatuses.has(transaction.status)) return false;
      if (dateFilter) {
        if (dateFilter.from && transaction.date < dateFilter.from) return false;
        if (dateFilter.to && transaction.date > dateFilter.to) return false;
      }
      if (amountFilter) {
        if (amountFilter.min !== null && transaction.amount < amountFilter.min) return false;
        if (amountFilter.max !== null && transaction.amount > amountFilter.max) return false;
      }
      return true;
    });
    renderTransactionsTable(filtered);
  }

  function wireChecklistFilter(
    filterKey: string,
    allCheckboxId: string,
    itemClass: string,
    setSelected: (next: Set<string>) => void,
  ): void {
    const popover = document.querySelector<HTMLElement>(`.th-filter-popover[data-filter="${filterKey}"]`);
    if (!popover) return;
    const allCheckbox = byId<HTMLInputElement>(allCheckboxId);

    function items(): HTMLInputElement[] {
      return Array.from(popover!.querySelectorAll<HTMLInputElement>(`.${itemClass}`));
    }

    function sync(): void {
      const checked = items();
      setSelected(new Set(checked.filter((item) => item.checked).map((item) => item.value)));
      allCheckbox.checked = checked.length > 0 && checked.every((item) => item.checked);
      setFilterActive(filterKey, checked.some((item) => !item.checked));
      applyTableFilters();
    }

    allCheckbox.addEventListener("change", () => {
      for (const item of items()) item.checked = allCheckbox.checked;
      sync();
    });

    popover.addEventListener("change", (event) => {
      if ((event.target as HTMLElement).classList.contains(itemClass)) sync();
    });
  }

  wireChecklistFilter("category", "filter-category-all", "filter-category-item", (next) => {
    selectedCategories = next;
  });
  wireChecklistFilter("status", "filter-status-all", "filter-status-item", (next) => {
    selectedStatuses = next;
  });

  for (const button of Array.from(document.querySelectorAll<HTMLButtonElement>("[data-filter-apply]"))) {
    button.addEventListener("click", () => {
      const key = button.dataset.filterApply;
      if (key === "date") {
        const from = byId<HTMLInputElement>("filter-date-from").value;
        const to = byId<HTMLInputElement>("filter-date-to").value;
        dateFilter = from || to ? { from, to } : null;
        setFilterActive("date", dateFilter !== null);
      } else if (key === "amount") {
        const minRaw = byId<HTMLInputElement>("filter-amount-min").value;
        const maxRaw = byId<HTMLInputElement>("filter-amount-max").value;
        const min = minRaw === "" ? null : Number(minRaw);
        const max = maxRaw === "" ? null : Number(maxRaw);
        amountFilter = min !== null || max !== null ? { min, max } : null;
        setFilterActive("amount", amountFilter !== null);
      }
      applyTableFilters();
      closeAllFilterPopovers();
    });
  }

  for (const button of Array.from(document.querySelectorAll<HTMLButtonElement>("[data-filter-reset]"))) {
    button.addEventListener("click", () => {
      const key = button.dataset.filterReset;
      if (key === "date") {
        byId<HTMLInputElement>("filter-date-from").value = "";
        byId<HTMLInputElement>("filter-date-to").value = "";
        dateFilter = null;
        setFilterActive("date", false);
      } else if (key === "amount") {
        byId<HTMLInputElement>("filter-amount-min").value = "";
        byId<HTMLInputElement>("filter-amount-max").value = "";
        amountFilter = null;
        setFilterActive("amount", false);
      }
      applyTableFilters();
      closeAllFilterPopovers();
    });
  }

  // Попап — не внутри <th> (table-scroll обрезал бы его своим overflow-x:auto,
  // см. ensureTransactionsPanelFitsFilters выше), а сосед .table-scroll внутри
  // .transactions-panel (position:relative). Поэтому top/left считаем сами —
  // но только один раз при открытии: раз якорь (.transactions-panel) обычный
  // блок в потоке страницы, а не position:fixed, абсолютный попап и так едет
  // вместе со страницей при скролле без пересчёта на каждый кадр.
  const filterTriggers = Array.from(document.querySelectorAll<HTMLButtonElement>(".th-filter-trigger"));
  const filterPopovers = new Map<string, HTMLElement>();
  for (const popover of Array.from(document.querySelectorAll<HTMLElement>(".th-filter-popover"))) {
    const key = popover.dataset.filter;
    if (key) filterPopovers.set(key, popover);
  }

  function closeAllFilterPopovers(): void {
    for (const trigger of filterTriggers) trigger.setAttribute("aria-expanded", "false");
    for (const popover of filterPopovers.values()) popover.hidden = true;
  }

  function positionFilterPopover(trigger: HTMLButtonElement, popover: HTMLElement): void {
    const panel = trigger.closest<HTMLElement>(".transactions-panel");
    if (!panel) return;
    const panelRect = panel.getBoundingClientRect();
    const triggerRect = trigger.getBoundingClientRect();
    popover.style.top = `${triggerRect.bottom - panelRect.top + 6}px`;
    popover.hidden = false;
    const left = triggerRect.left - panelRect.left - 12;
    const maxLeft = panelRect.width - popover.getBoundingClientRect().width - 4;
    popover.style.left = `${Math.max(0, Math.min(left, maxLeft))}px`;
  }

  for (const trigger of filterTriggers) {
    trigger.addEventListener("click", (event) => {
      event.stopPropagation();
      const key = trigger.dataset.filter;
      const popover = key ? filterPopovers.get(key) : undefined;
      if (!popover) return;
      const wasOpen = !popover.hidden;
      closeAllFilterPopovers();
      if (!wasOpen) {
        trigger.setAttribute("aria-expanded", "true");
        positionFilterPopover(trigger, popover);
      }
    });
  }

  document.addEventListener("click", (event) => {
    const target = event.target as Node;
    const insideTrigger = filterTriggers.some((trigger) => trigger.contains(target));
    const insidePopover = Array.from(filterPopovers.values()).some((popover) => popover.contains(target));
    if (!insideTrigger && !insidePopover) closeAllFilterPopovers();
  });

  function renderChatMessage(kind: "user" | "answer", text: string, steps?: ChatStep[] | null): void {
    const message = document.createElement("div");
    message.className = `msg ${kind}`;
    const content = document.createElement("div");
    // Пользователь уже видит свой вопрос в своём же пузыре чуть выше — дублировать
    // его в ответе не нужно (ответ рендерим как markdown, вопрос — как обычный текст).
    if (kind === "answer") {
      content.innerHTML = renderMarkdown(text);
      // Широкая таблица прокручивается внутри сообщения, а не вместе со всей перепиской.
      content.querySelectorAll("table").forEach((table) => {
        const scroll = document.createElement("div");
        scroll.className = "table-scroll";
        table.replaceWith(scroll);
        scroll.append(table);
      });
    } else {
      content.textContent = text;
    }
    message.append(content);
    const stepsBlock = renderSteps(steps);
    if (stepsBlock) message.append(stepsBlock);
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
    chatStatus.textContent = "";
    appendChatMessage("user", question);

    const pending = document.createElement("div");
    pending.className = "msg answer";
    pending.textContent = "Проверяю выписку…";
    chatLog.append(pending);
    chatLog.scrollTop = chatLog.scrollHeight;

    try {
      const answer = await gateway.askChat(question);
      if (!answer.text.trim()) throw new Error("Агент вернул пустой ответ.");
      pending.remove();
      renderChatMessage("answer", answer.text, answer.steps);
      chatSession.appendMessage({ kind: "answer", ...answer });
      chatStatus.textContent = "";
    } catch (error) {
      pending.remove();
      // Вопрос оборван сменой выписки (Gateway.clearStatement) — он больше не
      // относится к текущему экрану: не показываем по нему ошибку.
      if (isAbortError(error)) {
        chatStatus.textContent = "";
        return;
      }
      chatStatus.textContent = reportError("Не удалось получить ответ", error);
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
    showUpload(reportError("Не удалось восстановить выписку", error));
    byId<HTMLElement>("upload-status").classList.add("is-error");
  }
}
