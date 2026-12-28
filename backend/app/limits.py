import logging
import time
from collections import deque
from collections.abc import Callable

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 5 * 1024 * 1024
WINDOW_SECONDS = 60
MAX_REQUESTS = {
    "/statements/import": 20,
    "/chat/message": 20,
    "/chat/continue": 200,
}
CLEANUP_SIZE = 1000


class RequestLimits:
    def __init__(self, app: ASGIApp, clock: Callable[[], float] = time.monotonic):
        self._app = app
        self._clock = clock
        self._requests: dict[tuple[str, str], deque[float]] = {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = self._reject(scope) if scope["type"] == "http" and scope["method"] == "POST" else None
        await (response or self._app)(scope, receive, send)

    def _reject(self, scope: Scope) -> JSONResponse | None:
        headers = Headers(scope=scope)
        length = headers.get("content-length", "")
        if not length.isdecimal():
            return JSONResponse({"detail": "Не указан размер запроса."}, status_code=411)
        if int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Файл больше 5 МБ."}, status_code=413)

        limit = MAX_REQUESTS.get(scope["path"])
        if limit is None:
            return None
        address = self._address(scope, headers)
        wait = self._wait_seconds((address, scope["path"]), limit)
        if wait is None:
            return None
        logger.warning("лимит запросов: %s %s", address, scope["path"])
        return JSONResponse(
            {"detail": "Слишком много запросов. Подождите минуту и попробуйте снова."},
            status_code=429,
            headers={"Retry-After": str(wait)},
        )

    @staticmethod
    def _address(scope: Scope, headers: Headers) -> str:
        forwarded = headers.get("x-forwarded-for", "").rsplit(",", 1)[-1].strip()
        if forwarded:
            return forwarded
        client = scope.get("client")
        return client[0] if client else ""

    def _wait_seconds(self, key: tuple[str, str], limit: int) -> int | None:
        now = self._clock()
        if len(self._requests) > CLEANUP_SIZE:
            self._requests = {k: v for k, v in self._requests.items() if v[-1] > now - WINDOW_SECONDS}
        times = self._requests.setdefault(key, deque())
        while times and times[0] <= now - WINDOW_SECONDS:
            times.popleft()
        if len(times) >= limit:
            return int(times[0] + WINDOW_SECONDS - now) + 1
        times.append(now)
        return None
