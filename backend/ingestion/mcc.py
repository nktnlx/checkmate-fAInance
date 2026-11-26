from core.schemas import Category

# TODO: заполнить полную таблицу соответствий MCC → категория расходов
MCC_TO_CATEGORY: dict[str, Category] = {
    "5411": Category.GROCERIES,
    "4111": Category.TRANSPORT,
    "5815": Category.ENTERTAINMENT,
    "4900": Category.UTILITIES,
    "8011": Category.HEALTH,
}


def category_for_mcc(mcc: str | None) -> Category:
    if mcc is None:
        return Category.OTHER
    return MCC_TO_CATEGORY.get(mcc, Category.OTHER)
