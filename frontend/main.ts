import { createGateway } from "./gateway";
import { BrowserStorage } from "./storage/browser-storage";
import { ChatSessionStore } from "./storage/chat-session-store";
import { IndexToolRunner } from "./storage/index-tool-runner";
import { CHAT_SESSION_TTL_SECONDS } from "./ui/gateway";
import { initUi } from "./ui";

const storage = new IndexToolRunner();
const chatSession = new ChatSessionStore(new BrowserStorage(), CHAT_SESSION_TTL_SECONDS);
const gateway = createGateway(storage, chatSession);

initUi(gateway, chatSession);
