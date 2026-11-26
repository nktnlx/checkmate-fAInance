export interface ToolResult {
  [key: string]: unknown;
}

export interface ToolRunner {
  runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult>;
}
