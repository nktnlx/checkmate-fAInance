import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app import limits
from app.limits import MAX_BODY_BYTES, MAX_REQUESTS, WINDOW_SECONDS, RequestLimits

LIMIT = MAX_REQUESTS["/chat/message"]


@pytest.fixture
def clock():
    return [1000.0]


@pytest.fixture
def client(clock):
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def ok(path: str, request: Request) -> int:
        return len(await request.body())

    return TestClient(RequestLimits(app, clock=lambda: clock[0]))


def post(client, path="/chat/message", address="1.1.1.1"):
    return client.post(path, content=b"{}", headers={"x-forwarded-for": address})


def test_requests_over_limit_are_rejected_until_window_passes(client, clock):
    assert [post(client).status_code for _ in range(LIMIT)] == [200] * LIMIT

    rejected = post(client)
    assert rejected.status_code == 429
    assert "Слишком много запросов" in rejected.json()["detail"]
    assert 0 < int(rejected.headers["retry-after"]) <= WINDOW_SECONDS + 1

    clock[0] += WINDOW_SECONDS
    assert post(client).status_code == 200


def test_limit_is_counted_per_address_and_path(client):
    for _ in range(LIMIT + 1):
        post(client)

    assert post(client).status_code == 429
    assert post(client, address="2.2.2.2").status_code == 200
    assert post(client, path="/statements/import").status_code == 200
    assert post(client, path="/chat/stop").status_code == 200
    assert client.get("/chat/message", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200


def test_client_cannot_hide_behind_forged_address(client):
    codes = [post(client, address=f"10.0.0.{i}, 1.1.1.1").status_code for i in range(LIMIT + 1)]
    assert codes[-1] == 429


def test_body_size_is_limited(client):
    assert client.post("/statements/import", content=b"x" * MAX_BODY_BYTES).json() == MAX_BODY_BYTES
    assert client.post("/statements/import", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413
    assert client.post("/statements/import", content=iter([b"x"])).status_code == 411


def test_expired_addresses_are_forgotten(client, clock, monkeypatch):
    monkeypatch.setattr(limits, "CLEANUP_SIZE", 3)
    for i in range(5):
        post(client, address=f"3.3.3.{i}")
    clock[0] += WINDOW_SECONDS + 1
    post(client)
    assert len(client.app._requests) == 1


def test_application_uses_limits():
    from app.main import app

    assert RequestLimits in [middleware.cls for middleware in app.user_middleware]
