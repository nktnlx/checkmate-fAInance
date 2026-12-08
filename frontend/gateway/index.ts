import type { ChatSessionStore } from "../storage/chat-session-store";
import type { Gateway } from "../ui/gateway";
import { HttpGateway } from "./http-gateway";
import type { ToolRunner } from "./interfaces";

export function createGateway(toolRunner: ToolRunner, chatSession: ChatSessionStore): Gateway {
  return new HttpGateway(toolRunner, chatSession);
}
