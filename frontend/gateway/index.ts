import type { Backend } from "../ui/backend";
import { HttpBackend } from "./http-backend";
import type { ToolRunner } from "./interfaces";

export function createGateway(toolRunner: ToolRunner): Backend {
  return new HttpBackend(toolRunner);
}
