from pathlib import Path


class PromptReader:
    """Reads prompt text from a file, so callers never touch the filesystem directly and tests can mock it."""

    def read(self, path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")
