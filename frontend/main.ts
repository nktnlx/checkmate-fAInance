import { createGateway } from "./gateway";
import { BrowserStorage } from "./storage/browser-storage";
import { ChatSessionStore } from "./storage/chat-session-store";
import { IndexToolRunner } from "./storage/index-tool-runner";
import { CHAT_SESSION_TTL_SECONDS, type Gateway, type KeyValueStore } from "./ui/gateway";
import { DemoGateway } from "./ui/demo-gateway";
import { initUi } from "./ui";
import { initAbout } from "./ui/about";

class MemoryKeyValueStore implements KeyValueStore {
  private readonly values = new Map<string, string>();

  get(key: string): string | null {
    return this.values.get(key) ?? null;
  }

  set(key: string, value: string): void {
    this.values.set(key, value);
  }

  remove(key: string): void {
    this.values.delete(key);
  }
}

const demoMode = new URLSearchParams(window.location.search).get("demo") === "1";
let chatSession: ChatSessionStore;
let gateway: Gateway;

if (demoMode) {
  chatSession = new ChatSessionStore(new MemoryKeyValueStore(), CHAT_SESSION_TTL_SECONDS);
  gateway = new DemoGateway(() => chatSession.clear());
  document.body.classList.add("demo-mode");
  const topbarNote = document.getElementById("topbar-note");
  if (!topbarNote) throw new Error("#topbar-note не найден в разметке");
  topbarNote.textContent = "ДЕМО · файл не отправляется · API и LLM отключены";
  topbarNote.classList.add("demo-note");
  topbarNote.hidden = false;
} else {
  const storage = new IndexToolRunner();
  chatSession = new ChatSessionStore(new BrowserStorage(), CHAT_SESSION_TTL_SECONDS);
  gateway = createGateway(storage, chatSession);
}

initAbout();
void initUi(gateway, chatSession);
