from pathlib import Path


class PromptReader:
    """Читает текст промпта из файла по пути — инкапсулирует доступ к файловой
    системе, чтобы модули не трогали Path/open() напрямую и это было легко
    подменить в тестах (мокнуть read вместо патча файловой системы).
    """

    def read(self, path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")
