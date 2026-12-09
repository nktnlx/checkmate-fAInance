import re

from core.schemas import Category
from ingestion.statement_parsing import Row, normalized


MCC_CATEGORIES = {
    **dict.fromkeys(("5411", "5422", "5441", "5451", "5462", "5499"), Category.GROCERIES),
    **dict.fromkeys(("5812", "5813", "5814"), Category.DINING),
    **dict.fromkeys(("5611", "5621", "5641", "5651", "5661", "5691"), Category.CLOTHING),
    **dict.fromkeys(("5200", "5251", "5712", "5719"), Category.HOME_GOODS),
    **dict.fromkeys(("5722", "5732"), Category.ELECTRONICS),
    **dict.fromkeys(("5300", "5310", "5311", "5331"), Category.GENERAL_RETAIL),
    **dict.fromkeys(("4111", "4112", "4121", "4131", "4214", "4784", "5541", "5542", "7523"), Category.TRANSPORT),
    **dict.fromkeys(("4511", "4722", "7011"), Category.TRAVEL),
    **dict.fromkeys(("5815", "7832", "7922", "7991", "7996"), Category.ENTERTAINMENT),
    **dict.fromkeys(("4814", "4816", "4899", "4900"), Category.UTILITIES),
    **dict.fromkeys(("5912", "5975", "5976", "5977", "7997", "8011", "8021", "8041", "8062", "8099"), Category.HEALTH),
    **dict.fromkeys(("6010", "6011"), Category.CASH),
    "6300": Category.FINANCIAL_SERVICES,
}

BANK_CATEGORIES = {
    "супермаркеты": Category.GROCERIES,
    "продукты": Category.GROCERIES,
    "кафе и рестораны": Category.DINING,
    "одежда и обувь": Category.CLOTHING,
    "товары для дома": Category.HOME_GOODS,
    "электроника": Category.ELECTRONICS,
    "универсальные магазины": Category.GENERAL_RETAIL,
    "маркетплейсы": Category.MARKETPLACES,
    "городской транспорт": Category.TRANSPORT,
    "транспорт": Category.TRANSPORT,
    "такси": Category.TRANSPORT,
    "путешествия": Category.TRAVEL,
    "жилье и аренда": Category.HOUSING,
    "связь": Category.UTILITIES,
    "жкх": Category.UTILITIES,
    "аптеки": Category.HEALTH,
    "здоровье": Category.HEALTH,
    "развлечения": Category.ENTERTAINMENT,
    "онлайн-сервисы": Category.ONLINE_SERVICES,
    "зарплата": Category.SALARY,
    "переводы": Category.TRANSFERS,
    "наличные": Category.CASH,
    "финансовые услуги": Category.FINANCIAL_SERVICES,
}

# These descriptions identify an operation or a purchase even when the rest of the
# row names a merchant or has the broader category of a multi-purpose retailer.
OPERATION_RULES = (
    (Category.FINANCIAL_SERVICES, r"^(?:(?:nsf|overdraft|atm|wire|bank|monthly maintenance) fee\b|"
     r"(?:банковская )?комиссия\b|loan pmt\b|погашение (?:кредита|ипотеки)\b)"),
    (Category.CASH, r"^(?:atm (?:cash )?(?:withdrawal|deposit)|cash withdrawal|cash deposit)\b|"
     r"\b(?:снятие|выдача|внесение) наличных\b"),
    (Category.HOUSING, r"^ach rent\b|^(?:оплата аренды|плата за аренду) (?:жилья|квартиры|дома)\b"),
    (Category.TRANSFERS, r"^(?:(?:(?:web|online) )?xfer|transfer (?:to|from)|zelle|(?:(?:внешний|сбп) )?перевод)\b|"
     r"\b(?:банк|bank)\s*[-—:]\s*(?:перевод|transfer)\b|"
     r"^пополнение(?:[.]?\s+(?:через сбп|система быстрых платежей|счета)\b|[.]?$)"),
)

INCOME_RULES = (
    (Category.SALARY, r"^(?:(?:(?:зачисление|перечисление|перевод) )?заработн(?:ая плата|ой платы)|аванс по зарплате|"
     r"(?:direct dep(?:osit)? )?(?:payroll|salary))\b|^direct dep(?:osit)?\b.*\bpayroll$"),
    (Category.OTHER_INCOME, r"^direct dep(?:osit)? (?:social security|employer|government benefits?)\b|"
     r"^(?:социальная выплата|начисление процентов|(?:зачисление|выплата) (?:пенсии|пособия|стипендии))\b"),
)
INCOME_CATEGORIES = {category for category, _ in INCOME_RULES}
RETAIL_CATEGORIES = {Category.GENERAL_RETAIL, Category.MARKETPLACES}

DETAILED_PURCHASE_RULES = (
    (Category.TRANSPORT, r"\bcostco (?:gas|fuel)\b"),
    (Category.DINING, r"\b(?:uber\s+\*?eats|doordash|grubhub)\b"),
    (Category.ONLINE_SERVICES, r"\b(?:apple icloud|amazon prime|github)\b"),
    (Category.ELECTRONICS, r"\b(?:телевизор\w*|ноутбук\w*|холодильник\w*|стиральн\w+ машин\w+|laptop|television)\b"),
)

MERCHANT_RULES = (
    (Category.DINING, r"кафе|ресторан|фастфуд|пицц|coffee|kofebar|\bcafe\b|mcdonald|starbucks|"
     r"\b(?:chipotle|panera bread|subway|local diner|chick-fil-a|olive garden)\b"),
    (Category.GROCERIES, r"супермаркет|продукт|пятероч|перекр[её]ст|вкусвилл|магнит|grocer|supermarket|"
     r"perekrestok|pyaterochka|magnit|kroger|safeway|trader joe|whole foods|\b(?:aldi|7-eleven|bakery)\b"),
    (Category.CLOTHING, r"одежд|одежн|\b(?:nike|h&m|lamoda|gloria jeans|uniqlo)\b"),
    (Category.HOME_GOODS, r"хозтовар|товар\w* для дома|\b(?:home depot|lowe's|ikea|леруа мерлен|лемана про)\b"),
    (Category.ELECTRONICS, r"электроник|\b(?:technosklad|best buy|apple store|ситилинк|м[.]видео)\b"),
    (Category.TRAVEL, r"\b(?:marriott|southwest|delta air lines|booking[.]com|airbnb|amtrak|аэрофлот|airlines? tickets?)\b|авиабилет"),
    (Category.TRANSPORT, r"транспорт|проезд|такси|метрополитен|ржд|парковк|\bазс\b|\b(?:taxi|parking|lyft|shell|"
     r"railway|exxonmobil|chevron|e-zpass|mta transit|spothero|metro kazan|transport\*metro|uber\s+\*?trip|uber technologies)\b"),
    (Category.UTILITIES, r"жкх|жку|электричеств|электроэнерги|коммуналь|интернет|телеком|ростелеком|\bмтс\b|dom[.]ru|"
     r"\b(?:utilities|utility|electric|gas bill|verizon|comcast|at&t|xfinity|t-mobile|conedison)\b"),
    (Category.HEALTH, r"аптек|медицин|здоров|стоматолог|фитнес|pharma|apteka|zdravsiti|"
     r"\b(?:cvs|walgreens|dentist|dental clinic|medical|blue cross|gym|planet fitness|family clinic|lenscrafters)\b"),
    (Category.ENTERTAINMENT, r"развлечен|кино|streaming|netflix|spotify|cinema|яндекс плюс|yandex\*plus|"
     r"\bokko\b|disney\+|\b(?:hulu|amc theatres)\b"),
    (Category.FINANCIAL_SERVICES, r"\b(?:state farm|geico auto|страховой взнос)\b"),
    (Category.MARKETPLACES, r"маркетплейс|\b(?:ozon|wildberries|amzn mktp|amazon[.]com|ebay|etsy)\b"),
    (Category.GENERAL_RETAIL, r"\b(?:wal[ -]?mart|wm supercenter|target|costco|macy's)\b"),
)


def match_category(text: str, rules: tuple[tuple[Category, str], ...]) -> Category | None:
    return next((category for category, pattern in rules if re.search(pattern, text)), None)


def category_by_rules(row: Row) -> Category | None:
    description = normalized(row.description)
    category = match_category(description, OPERATION_RULES)
    if category and category is not Category.TRANSFERS:
        return category
    if row.amount > 0:
        income = match_category(description, INCOME_RULES)
        if income:
            return income
    if category:
        return category

    detail = match_category(description, DETAILED_PURCHASE_RULES)
    if detail:
        return detail

    mcc_category = MCC_CATEGORIES.get(row.mcc)
    bank_category = BANK_CATEGORIES.get(normalized(row.bank_category))
    if row.amount <= 0 and bank_category in INCOME_CATEGORIES:
        bank_category = None
    for known in (mcc_category, bank_category):
        if known and known not in RETAIL_CATEGORIES:
            return known
    if re.fullmatch(r"(?:direct dep(?:osit)?|сбп|оплата|покупка)[. ]*", description):
        return Category.OTHER
    return match_category(description, MERCHANT_RULES) or bank_category or mcc_category
