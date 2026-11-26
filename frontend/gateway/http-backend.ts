import type { Backend, Label, SummaryResult, Transaction } from "../ui/backend";
import type { ToolRunner } from "./interfaces";

interface ChatResponse {
  status: "need_data" | "done";
  thread_id: string;
  answer?: string;
  tool?: string;
  tool_args?: Record<string, unknown>;
}

export class HttpBackend implements Backend {
  constructor(private readonly toolRunner: ToolRunner) {}

  async importStatement(file: File): Promise<Transaction[]> {
    void file;
    // TODO: POST /statements/import (multipart/form-data) → Transaction[]
    return [];
  }

  async getSummary(transactions: Transaction[]): Promise<SummaryResult> {
    void transactions;
    // TODO: POST /analytics/summary → SummaryResult
    return { byCategory: {}, byMonth: {} };
  }

  async getLabeled(transactions: Transaction[], label: Label): Promise<Transaction[]> {
    void transactions;
    void label;
    // TODO: POST /analytics/labeled → Transaction[]
    return [];
  }

  async askChat(question: string): Promise<string> {
    // TODO: POST /chat/message { question } → ChatResponse
    let response: ChatResponse = { status: "done", thread_id: "mock-thread-id", answer: "mock-answer" };

    while (response.status === "need_data") {
      const result = await this.toolRunner.runTool(response.tool ?? "", response.tool_args ?? {});
      // TODO: POST /chat/continue { thread_id, result } → ChatResponse
      response = { status: "done", thread_id: response.thread_id, answer: "mock-answer" };
      void result;
    }

    return response.answer ?? "";
  }
}
