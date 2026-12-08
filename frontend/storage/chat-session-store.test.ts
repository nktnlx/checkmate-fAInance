import { beforeEach, describe, expect, it, vi } from "vitest";

import type { KeyValueStore } from "../ui/gateway";
import { ChatSessionStore } from "./chat-session-store";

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

const TTL_SECONDS = 1800;

describe("ChatSessionStore", () => {
  let store: FakeStore;
  let session: ChatSessionStore;

  beforeEach(() => {
    store = new FakeStore();
    session = new ChatSessionStore(store, TTL_SECONDS);
    vi.useRealTimers();
  });

  it("без предыдущей активности threadId/лог пусты", () => {
    expect(session.loadThreadId()).toBeNull();
    expect(session.loadMessages()).toEqual([]);
  });

  it("сохранённый threadId/сообщения читаются обратно, пока не истёк TTL", () => {
    session.saveThreadId("thread-1");
    session.appendMessage({ kind: "user", text: "Сколько я потратил?" });
    session.appendMessage({ kind: "answer", text: "5 740,07" });

    expect(session.loadThreadId()).toBe("thread-1");
    expect(session.loadMessages()).toEqual([
      { kind: "user", text: "Сколько я потратил?" },
      { kind: "answer", text: "5 740,07" },
    ]);
  });

  it("после истечения TTL threadId и лог считаются пустыми (не просто поздно удалёнными)", () => {
    vi.useFakeTimers();
    vi.setSystemTime(0);
    session.saveThreadId("thread-1");
    session.appendMessage({ kind: "user", text: "Вопрос" });

    vi.setSystemTime((TTL_SECONDS + 1) * 1000);

    expect(session.loadThreadId()).toBeNull();
    expect(session.loadMessages()).toEqual([]);
    vi.useRealTimers();
  });

  it("appendMessage после истечения TTL начинает лог заново, а не дописывает к старому", () => {
    vi.useFakeTimers();
    vi.setSystemTime(0);
    session.appendMessage({ kind: "user", text: "Старый вопрос" });

    vi.setSystemTime((TTL_SECONDS + 1) * 1000);
    session.appendMessage({ kind: "user", text: "Новый вопрос" });

    expect(session.loadMessages()).toEqual([{ kind: "user", text: "Новый вопрос" }]);
    vi.useRealTimers();
  });

  it("clear() стирает threadId, лог и метку активности", () => {
    session.saveThreadId("thread-1");
    session.appendMessage({ kind: "user", text: "Вопрос" });

    session.clear();

    expect(session.loadThreadId()).toBeNull();
    expect(session.loadMessages()).toEqual([]);
  });

  it("saveThreadId/appendMessage продлевают активность (сдвигают TTL вперёд)", () => {
    vi.useFakeTimers();
    vi.setSystemTime(0);
    session.saveThreadId("thread-1");

    // почти истёк TTL, но каждое сообщение продлевает окно
    vi.setSystemTime((TTL_SECONDS - 1) * 1000);
    session.appendMessage({ kind: "user", text: "Ещё вопрос" });

    vi.setSystemTime((TTL_SECONDS - 1) * 1000 + (TTL_SECONDS - 1) * 1000);
    expect(session.loadThreadId()).toBe("thread-1");
    vi.useRealTimers();
  });
});
