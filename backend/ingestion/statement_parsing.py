"""Read the supported statement layouts before categorization."""

import csv
import io
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError
from pdfplumber.utils.exceptions import PdfminerException

from core.schemas import Status

ZERO = Decimal("0")
DATE = re.compile(r"\d{2}[./]\d{2}[./](?:\d{4}|\d{2})")
TIME = re.compile(r"\d{2}:\d{2}(?::\d{2})?")
MONEY = re.compile(r"[+-]?\d[\d .,\u00a0\u202f]*[.,]\d{2}")
STATUSES = {
    "ok": Status.COMPLETED, "ок": Status.COMPLETED, "completed": Status.COMPLETED, "успешно": Status.COMPLETED,
    "исполнено": Status.COMPLETED, "проведено": Status.COMPLETED,
    "pending": Status.PENDING, "in progress": Status.PENDING, "в обработке": Status.PENDING,
    "failed": Status.FAILED, "declined": Status.FAILED, "отклонено": Status.FAILED,
    "reversed": Status.REVERSED, "cancelled": Status.REVERSED, "отменено": Status.REVERSED,
}


class StatementError(ValueError):
    """The uploaded file cannot be safely imported."""


@dataclass(frozen=True)
class Row:
    moment: datetime
    description: str
    amount: Decimal
    currency: str
    identity: tuple[str, ...]
    status: Status = Status.COMPLETED
    mcc: str | None = None
    bank_category: str = ""
    external_id: str | None = None
    balance: Decimal | None = None


def normalized(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def money(text: str, separator: str, *, unsigned_debit: bool = False) -> Decimal:
    clean = re.sub(r"\s+", "", text.strip().replace("−", "-"))
    currency = r"(?:[A-Z]{3}|₽|\$|€|£)"
    clean = re.sub(rf"^{currency}|{currency}$", "", clean)
    if clean.startswith("(") and clean.endswith(")"):
        clean = "-" + clean[1:-1]
    integer = r"(?:\d+|\d{1,3}(?:\.\d{3})+)" if separator == "," else r"(?:\d+|\d{1,3}(?:,\d{3})+)"
    if not re.fullmatch(rf"[+-]?{integer}(?:{re.escape(separator)}\d{{1,2}})?", clean):
        raise StatementError("В выписке есть сумма в неподдерживаемом формате.")
    value = Decimal(clean.replace(".", "").replace(",", ".") if separator == "," else clean.replace(",", ""))
    return -abs(value) if unsigned_debit and not clean.startswith("+") else value


def timestamp(text: str, *, american: bool = False) -> datetime:
    date_text, _, time_text = " ".join(text.split()).partition(" ")
    for pattern in (("%m/%d/%Y", "%m/%d/%y") if american else ("%d.%m.%Y", "%d.%m.%y")):
        try:
            value = datetime.strptime(date_text, pattern)
        except ValueError:
            continue
        if not time_text:
            return value
        if TIME.fullmatch(time_text):
            parts = [int(part) for part in time_text.split(":")]
            try:
                return value.replace(hour=parts[0], minute=parts[1], second=parts[2] if len(parts) == 3 else 0)
            except ValueError:
                break
    raise StatementError("В выписке есть некорректная дата или время операции.")


def decode_csv(data: bytes) -> str:
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            return data.decode("utf-16")
        return data.decode("utf-8-sig")
    except UnicodeError:
        try:
            return data.decode("cp1251")
        except UnicodeError as exc:
            raise StatementError("Не удалось определить кодировку CSV.") from exc


def parse_csv(data: bytes) -> tuple[list[Row], dict[str, Decimal]]:
    text = decode_csv(data)
    for delimiter in (";", ","):
        try:
            cells = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=delimiter, strict=True)]
        except csv.Error:
            continue
        for index, cells_row in enumerate(cells):
            fields = [normalized(cell) for cell in cells_row]
            if {"дата операции", "сумма операции", "описание"}.issubset(fields):
                return csv_transactions(fields, cells[index + 1:], american=False), {}
            if {"date", "description", "amount", "running bal."}.issubset(fields):
                totals = {}
                for summary in cells[:index]:
                    if not summary:
                        continue
                    prefix = normalized(summary[0])
                    for label, key in (("beginning balance", "opening"), ("ending balance", "closing"),
                                       ("total credits", "income"), ("total debits", "expenses")):
                        if prefix.startswith(label):
                            totals[key] = money(summary[-1], ".")
                return csv_transactions(fields, cells[index + 1:], american=True), totals
    raise StatementError("Не найден заголовок поддерживаемой выписки CSV.")


def csv_transactions(fields: list[str], cells: list[list[str]], *, american: bool) -> list[Row]:
    rows = []
    for index, values in enumerate(cells, 1):
        if not any(values):
            continue
        if len(values) != len(fields):
            raise StatementError(f"Неверное число столбцов в строке операции {index}.")
        fields_values = dict(zip(fields, values, strict=True))
        field = fields_values.get
        if american:
            rows.append(Row(timestamp(field("date", ""), american=True), field("description", ""),
                            money(field("amount", ""), "."), "USD", ("us-csv", *values),
                            balance=money(field("running bal.", ""), ".")))
            continue

        amount = field("сумма в валюте счета") or field("сумма платежа") or field("сумма операции", "")
        currency = field("валюта счета") or field("валюта платежа") or field("валюта операции", "RUB")
        raw_status = normalized(field("статус", ""))
        if raw_status and raw_status not in STATUSES:
            raise StatementError(f"Неизвестный статус операции в строке {index}.")
        mcc = field("mcc", "")
        rows.append(Row(timestamp(field("дата операции", "")), field("описание", ""), money(amount, ","),
                        currency.upper(), ("ru-csv", *values), STATUSES.get(raw_status, Status.COMPLETED),
                        mcc if re.fullmatch(r"\d{4}", mcc) else None,
                        field("ваша категория") or field("категория по-умолчанию") or field("категория", ""),
                        field("id операции") or field("идентификатор операции") or None))
    return rows


@dataclass(frozen=True)
class PdfLayout:
    name: str
    width: int
    header: str
    header_x: tuple[int, int]
    description_x: tuple[int, int]
    amount_x: tuple[int, int]
    balance_x: tuple[int, int] | None
    currency: str = "RUB"
    separator: str = ","


SBER = PdfLayout("sber", 595, "категория", (135, 220), (151, 366), (368, 478), (483, 557))
TBANK = PdfLayout("tbank", 595, "обработки", (117, 214), (211, 388), (478, 557), None, separator=".")
US = PdfLayout("us-pdf", 612, "credits", (350, 430), (121, 351), (351, 416), (494, 574), "USD", ".")


def pdf_layout(text: str) -> PdfLayout:
    first = normalized(text)
    sber_titles = ("выписка по счету дебетовой карты", "выписка по платежному счету")
    if (any(title in first for title in sber_titles)
            and all(field in first for field in ("код авторизации", "категория", "остаток"))):
        return SBER
    if ("выписка по договору" in first
            and {"дата", "обработки", "описание"}.issubset(first.split())):
        return TBANK
    if "checking account statement" in first and "credits debits balance" in first:
        return US
    if not first:
        raise StatementError("Формат PDF-выписки не поддерживается. Нужен PDF с текстовым слоем.")
    raise StatementError("Формат PDF-выписки не поддерживается.")


def column(words: list[dict], bounds: tuple[int, int], top: float, bottom: float) -> str:
    left, right = bounds
    selected = [word for word in words if left <= word["x0"] < right and top <= word["top"] < bottom]
    selected.sort(key=lambda word: (round(word["top"], 1), word["x0"]))
    return " ".join(word["text"] for word in selected)


def pdf_page_rows(page, layout: PdfLayout) -> list[Row]:
    scale = layout.width / page.width
    words = [{**word, "x0": word["x0"] * scale} for word in page.extract_words(x_tolerance=1.5, y_tolerance=2.5)]
    headers = [word["top"] for word in words if layout.header_x[0] <= word["x0"] < layout.header_x[1]
               and normalized(word["text"]) == layout.header]
    if not headers and layout is not TBANK:
        return []

    first_header = min(headers, default=page.height)
    date_right = {SBER: 146, TBANK: 122, US: 117}[layout]
    anchors = []
    for word in words:
        y = word["top"]
        if not (35 <= word["x0"] < 70 and DATE.fullmatch(word["text"])):
            continue
        if y <= first_header + 8:
            # T-Bank can continue the previous card's rows with no heading on this part of the page.
            if layout is not TBANK:
                continue
            posting = column(words, (127, 210), y - 3, y + 6)
            operation_amount = column(words, (388, 477), y - 3, y + 6)
            account_amount = column(words, layout.amount_x, y - 3, y + 6)
            if not (DATE.fullmatch(posting) and MONEY.search(operation_amount) and MONEY.search(account_amount)):
                continue
        displayed = column(words, (35, date_right), y - 3, y + 4)
        if layout is not SBER or TIME.fullmatch(displayed.split()[-1]):
            anchors.append((y, displayed))

    rows = []
    section_titles = [word["top"] for word in words if 45 <= word["x0"] < 75
                      and normalized(word["text"]) == "операции"] if layout is TBANK else []
    for index, (y, displayed) in enumerate(anchors):
        end = anchors[index + 1][0] - 4 if index + 1 < len(anchors) else page.height - 54
        end = min((top - 3 for top in section_titles if y + 8 < top < end), default=end)
        top, bottom = y - 3, y + 6
        description_top = y + 6 if layout is SBER else top
        hint = ""
        posting = ""
        foreign_amount = ""
        if layout is SBER:
            hint = column(words, layout.description_x, top, bottom)
            posting = column(words, (35, 146), y + 6, min(y + 17, end))
            foreign_amount = column(words, layout.amount_x, y + 6, min(y + 18, end))
        elif layout is TBANK:
            posting = column(words, (127, 210), top, bottom)
            foreign_amount = column(words, (388, 477), top, bottom)

        description = column(words, layout.description_x, description_top, end)
        raw_amount = column(words, layout.amount_x, top, bottom)
        raw_balance = column(words, layout.balance_x, top, bottom) if layout.balance_x else ""
        if layout is US:
            debit = column(words, (416, 490), top, bottom)
            if bool(raw_amount) == bool(debit):
                raise StatementError("В строке PDF ожидается одна сумма прихода или расхода.")
            value = abs(money(raw_amount or debit, ".")) * (-1 if debit else 1)
        else:
            value = money(raw_amount, layout.separator, unsigned_debit=True)
        identity = (layout.name, displayed, posting, hint, description, raw_amount,
                    str(value), foreign_amount, raw_balance)
        rows.append(Row(timestamp(displayed, american=layout is US), description, value, layout.currency,
                        identity, bank_category=hint, balance=money(raw_balance, layout.separator) if raw_balance else None))
    return rows


def pdf_totals(text: str, layout: PdfLayout) -> dict[str, Decimal]:
    totals = {}
    for line in text.splitlines():
        label = normalized(line)
        amounts = MONEY.findall(DATE.sub("", line).replace("−", "-"))
        if not amounts:
            continue
        if layout is TBANK and label.startswith("баланс на "):
            key = "closing" if "opening" in totals else "opening"
        elif label.startswith(("начальный остаток", "остаток на ", "beginning balance")):
            key = "closing" if "opening" in totals else "opening"
        elif label.startswith(("конечный остаток", "ending balance")):
            key = "closing"
        elif label.startswith(("пополнение", "поступления", "суммарные поступления", "total credits")):
            key = "income"
        elif label.startswith(("списания", "списание", "суммарные списания", "total debits")):
            key = "expenses"
        else:
            continue
        totals[key] = money(amounts[-1], layout.separator)
    return totals


def parse_pdf(data: bytes) -> tuple[list[Row], dict[str, Decimal]]:
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if not pdf.pages:
                raise StatementError("PDF не содержит страниц.")
            first_page = pdf.pages[0].extract_text() or ""
            layout = pdf_layout(first_page)
            rows = [row for page in pdf.pages for row in pdf_page_rows(page, layout)]
            summary = first_page
            if layout is SBER:
                page = pdf.pages[0]
                summary = page.crop((page.width * 0.56, 0, page.width, page.height * 0.34)).extract_text() or ""
            return rows, pdf_totals(summary, layout)
    except StatementError:
        raise
    except (PdfminerException, PDFSyntaxError, PDFPasswordIncorrect, ValueError, EOFError) as exc:
        raise StatementError("Не удалось прочитать PDF-выписку.") from exc


def check_balances(rows: list[Row], totals: dict[str, Decimal]) -> None:
    completed = [row for row in rows if row.status is Status.COMPLETED]
    income = sum((row.amount for row in completed if row.amount > ZERO), ZERO)
    expenses = sum((-row.amount for row in completed if row.amount < ZERO), ZERO)
    if (("income" in totals and totals["income"] != income)
            or ("expenses" in totals and abs(totals["expenses"]) != expenses)):
        raise StatementError("Итоги выписки расходятся с суммами операций.")
    if "opening" in totals and "closing" in totals and totals["opening"] + income - expenses != totals["closing"]:
        raise StatementError("Итоги выписки расходятся: конечный остаток не совпадает с расчётом по операциям.")

    with_balance = [row for row in completed if row.balance is not None]
    if not with_balance:
        return

    def consistent(sequence: list[Row]) -> bool:
        running = totals.get("opening")
        for row in sequence:
            if running is None:
                running = row.balance
            else:
                running += row.amount
                if row.balance is not None and running != row.balance:
                    return False
        return running is None or "closing" not in totals or running == totals["closing"]

    if not consistent(completed) and not consistent(completed[::-1]):
        raise StatementError("Остатки по операциям выписки не сходятся.")


def read_statement(data: bytes, filename: str) -> list[Row]:
    if not data.strip():
        raise StatementError("Файл выписки пуст.")
    suffix = Path(filename).suffix.lower()
    if data.lstrip().startswith(b"%PDF-") or suffix == ".pdf":
        rows, totals = parse_pdf(data)
    elif suffix in {".csv", ""}:
        rows, totals = parse_csv(data)
    else:
        raise StatementError("Для импорта нужен файл CSV или PDF.")
    if not rows:
        raise StatementError("В выписке не найдено операций.")
    unique_rows = list({row.identity: row for row in rows}.values())
    if len({row.currency for row in unique_rows}) != 1 or not re.fullmatch(r"[A-Z]{3}", unique_rows[0].currency):
        raise StatementError("Выписка должна содержать операции в одной валюте счёта.")
    check_balances(unique_rows, totals)
    return unique_rows
