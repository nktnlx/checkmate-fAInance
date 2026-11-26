import type { ToolResult, ToolRunner } from "../gateway/interfaces";

export class IndexToolRunner implements ToolRunner {
  async runTool(tool: string, args: Record<string, unknown>): Promise<ToolResult> {
    void args;
    // TODO: превратить tool/args в запрос к IndexedDB (курсоры/индексы), агрегировать
    switch (tool) {
      case "get_summary":
        return { byCategory: {}, byMonth: {} };
      case "get_labeled":
        return { transactions: [] };
      case "get_transactions":
        // TODO: вернуть все операции текущей выписки из IndexedDB
        return { transactions: [] };
      case "save_transactions":
        // TODO: записать операции, пришедшие после /statements/import, в IndexedDB
        return {};
      default:
        return {};
    }
  }
}
