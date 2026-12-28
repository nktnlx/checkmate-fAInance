import { beforeEach, describe, expect, it, vi } from "vitest";

import { ChatSessionStore } from "../storage/chat-session-store";
import { type KeyValueStore, RequestLimitError, StatementRejectedError } from "../ui/gateway";
import type { ToolResult, ToolRunner } from "./interfaces";
import { HttpGateway } from "./http-gateway";

class FakeStore implements KeyValueStore {
  private data = new Map<string, string>();

  get(key: string): string | null {
    return this.data.get(key) ?? null;
  }

  set(key: string, value: string): void {
    this.data.set(key, value);
  }

  remove(key: string): void {
    this.data.delete(key);
  }
}

class FakeToolRunner implements ToolRunner {
  calls: Array<{ tool: string; args: Record<string, unknown> }> = [];

  async runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult> {
    this.calls.push({ tool, args });
    return {};
  }
}

function hangingFetch(): typeof fetch {
  return vi.fn((_path: unknown, init?: RequestInit) => {
    return new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => {
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  }) as unknown as typeof fetch;
}

function jsonFetch(response: unknown): typeof fetch {
  return vi.fn(async () => new Response(JSON.stringify(response), { status: 200 })) as unknown as typeof fetch;
}

describe("HttpGateway", () => {
  let toolRunner: FakeToolRunner;
  let chatSession: ChatSessionStore;
  let gateway: HttpGateway;

  beforeEach(() => {
    toolRunner = new FakeToolRunner();
    chatSession = new ChatSessionStore(new FakeStore(), 1800);
    gateway = new HttpGateway(toolRunner, chatSession);
  });

  it("clearStatement чистит chatSession, IndexedDB и шлёт /chat/stop со старым thread_id", async () => {
    chatSession.saveThreadId("thread-1");
    const fetchMock = jsonFetch({});
    vi.stubGlobal("fetch", fetchMock);

    await gateway.clearStatement();

    expect(chatSession.loadThreadId()).toBeNull();
    expect(toolRunner.calls).toContainEqual({ tool: "save_transactions", args: { transactions: [] } });
    expect(fetchMock).toHaveBeenCalledWith(
      "/chat/stop",
      expect.objectContaining({ body: JSON.stringify({ thread_id: "thread-1" }) }),
    );

    vi.unstubAllGlobals();
  });

  it("clearStatement без существующего threadId не шлёт /chat/stop", async () => {
    const fetchMock = jsonFetch({});
    vi.stubGlobal("fetch", fetchMock);

    await gateway.clearStatement();

    expect(fetchMock).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it("clearStatement обрывает зависший askChat (AbortError, а не тихое зависание)", async () => {
    vi.stubGlobal("fetch", hangingFetch());

    const pending = gateway.askChat("Сколько у меня подписок?");
    const assertion = expect(pending).rejects.toThrow();

    await gateway.clearStatement();
    await assertion;

    vi.unstubAllGlobals();
  });

  it("askChat возвращает текст и шаги расчёта, а без steps в ответе — null", async () => {
    const steps = [{ tool: "calculate", args: { expressions: ["1 + 2"] }, result: { "1 + 2": 3 } }];
    vi.stubGlobal("fetch", jsonFetch({ status: "done", thread_id: "t", answer: "3", steps }));
    expect(await gateway.askChat("Сколько?")).toEqual({ text: "3", steps });

    vi.stubGlobal("fetch", jsonFetch({ status: "done", thread_id: "t", answer: "Нет" }));
    expect(await gateway.askChat("Верни деньги")).toEqual({ text: "Нет", steps: null });

    vi.unstubAllGlobals();
  });

  it("askChat повторяет запрос, который не дошёл до бэкенда (408), с тем же телом", async () => {
    const replies = [
      new Response(JSON.stringify({ status: "need_data", thread_id: "t", tool: "get_transactions" }), { status: 200 }),
      new Response(null, { status: 408 }),
      new Response(JSON.stringify({ status: "done", thread_id: "t", answer: "3" }), { status: 200 }),
    ];
    const fetchMock = vi.fn(async (_path: unknown, _init?: RequestInit) => replies.shift()!);
    vi.stubGlobal("fetch", fetchMock);

    expect((await gateway.askChat("Сколько?")).text).toBe("3");

    expect(fetchMock.mock.calls.map(([path]) => path)).toEqual(["/chat/message", "/chat/continue", "/chat/continue"]);
    expect(fetchMock.mock.calls[2][1]?.body).toBe(fetchMock.mock.calls[1][1]?.body);
    expect(toolRunner.calls).toHaveLength(1);

    vi.unstubAllGlobals();
  });

  it("askChat сдаётся после трёх 408 подряд, а другие ошибки не повторяет", async () => {
    for (const [status, calls] of [[408, 3], [502, 1], [500, 1]]) {
      const fetchMock = vi.fn(async () => new Response(null, { status }));
      vi.stubGlobal("fetch", fetchMock);

      await expect(gateway.askChat("Сколько?")).rejects.toThrow(String(status));
      expect(fetchMock).toHaveBeenCalledTimes(calls);
    }

    vi.unstubAllGlobals();
  });

  it("importStatement повторяет загрузку, которая не дошла до бэкенда (408), и сдаётся после трёх", async () => {
    const file = new File(["dummy"], "statement.csv", { type: "text/csv" });
    const replies = [new Response(null, { status: 408 }), new Response("[]", { status: 200 })];
    const fetchMock = vi.fn(async (_path: unknown, _init?: RequestInit) => replies.shift()!);
    vi.stubGlobal("fetch", fetchMock);

    expect(await gateway.importStatement(file)).toEqual([]);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect((fetchMock.mock.calls[1][1]?.body as FormData).get("file")).toBeInstanceOf(File);

    for (const [status, calls] of [[408, 3], [502, 1], [500, 1]]) {
      const failing = vi.fn(async () => new Response(null, { status }));
      vi.stubGlobal("fetch", failing);
      await expect(gateway.importStatement(file)).rejects.toThrow(String(status));
      expect(failing).toHaveBeenCalledTimes(calls);
    }

    vi.unstubAllGlobals();
  });

  it("при превышении лимита запросов импорт и чат сообщают об этом без повторов", async () => {
    const fetchMock = vi.fn(async () => new Response("{}", { status: 429 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(gateway.askChat("Сколько?")).rejects.toBeInstanceOf(RequestLimitError);
    await expect(gateway.importStatement(new File(["x"], "s.csv"))).rejects.toBeInstanceOf(RequestLimitError);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    vi.unstubAllGlobals();
  });

  it("importStatement передаёт причину отказа от бэкенда, а внутренние ошибки — нет", async () => {
    const file = new File(["dummy"], "statement.csv", { type: "text/csv" });
    const respond = (status: number, body: unknown) =>
      vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status })));

    respond(422, { detail: "В выписке не найдено операций." });
    const rejected = await gateway.importStatement(file).catch((error: unknown) => error);
    expect(rejected).toBeInstanceOf(StatementRejectedError);
    expect((rejected as Error).message).toBe("В выписке не найдено операций.");

    for (const [status, body] of [[422, { detail: [{ msg: "Field required" }] }], [500, { detail: "секрет" }]] as const) {
      respond(status, body);
      const failure = await gateway.importStatement(file).catch((error: unknown) => error);
      expect(failure).not.toBeInstanceOf(StatementRejectedError);
      expect((failure as Error).message).toBe(`/statements/import вернул ${status}`);
    }

    vi.unstubAllGlobals();
  });

  it("importStatement вызывает clearStatement до сохранения новой выписки", async () => {
    chatSession.saveThreadId("old-thread");
    const fetchMock = vi.fn(async (path: unknown) => {
      if (path === "/chat/stop") return new Response(JSON.stringify({}), { status: 200 });
      return new Response(JSON.stringify([{ id: "tx-1" }]), { status: 200 });
    }) as unknown as typeof fetch;
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["dummy"], "statement.csv", { type: "text/csv" });
    await gateway.importStatement(file);

    expect(chatSession.loadThreadId()).toBeNull();
    expect(toolRunner.calls.map((c) => c.tool)).toEqual(["save_transactions", "save_transactions"]);
    expect(toolRunner.calls[1]).toEqual({ tool: "save_transactions", args: { transactions: [{ id: "tx-1" }] } });

    vi.unstubAllGlobals();
  });
});
