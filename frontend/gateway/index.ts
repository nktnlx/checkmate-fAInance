import type { Gateway } from "../ui/gateway";
import { HttpGateway } from "./http-gateway";
import type { ToolRunner } from "./interfaces";

export function createGateway(toolRunner: ToolRunner): Gateway {
  return new HttpGateway(toolRunner);
}
