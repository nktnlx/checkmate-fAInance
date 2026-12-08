import type { ChatMessage, KeyValueStore } from "../ui/gateway";

const THREAD_ID_KEY = "checkmate.chat.threadId";
const MESSAGES_KEY = "checkmate.chat.messages";
const LAST_ACTIVITY_KEY = "checkmate.chat.lastActivity";

// Один источник истины на "жива ли ещё сессия чата" для threadId (HttpGateway)
// и видимого лога (ui/index.ts) — общая метка последней активности, не две
// раздельные проверки в разных модулях, которые могли бы разойтись (например,
// threadId уже считается протухшим, а лог ещё показывается как актуальный).
export class ChatSessionStore {
  constructor(
    private readonly store: KeyValueStore,
    private readonly ttlSeconds: number,
  ) {}

  private isStale(): boolean {
    const lastActivity = Number(this.store.get(LAST_ACTIVITY_KEY) ?? "0");
    return !lastActivity || Date.now() - lastActivity > this.ttlSeconds * 1000;
  }

  private touch(): void {
    this.store.set(LAST_ACTIVITY_KEY, String(Date.now()));
  }

  loadThreadId(): string | null {
    if (this.isStale()) return null;
    return this.store.get(THREAD_ID_KEY);
  }

  saveThreadId(threadId: string): void {
    this.store.set(THREAD_ID_KEY, threadId);
    this.touch();
  }

  loadMessages(): ChatMessage[] {
    if (this.isStale()) return [];
    const raw = this.store.get(MESSAGES_KEY);
    if (!raw) return [];
    try {
      return JSON.parse(raw) as ChatMessage[];
    } catch {
      return [];
    }
  }

  appendMessage(message: ChatMessage): void {
    const messages = [...this.loadMessages(), message];
    this.store.set(MESSAGES_KEY, JSON.stringify(messages));
    this.touch();
  }

  clear(): void {
    this.store.remove(THREAD_ID_KEY);
    this.store.remove(MESSAGES_KEY);
    this.store.remove(LAST_ACTIVITY_KEY);
  }
}
