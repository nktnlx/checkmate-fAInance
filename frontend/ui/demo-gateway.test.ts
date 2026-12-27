import { describe, expect, it, vi } from "vitest";
import { DemoGateway } from "./demo-gateway";

describe("DemoGateway", () => {
  it("uses the synthetic dataset and resets demo chat on import", async () => {
    const resetChat = vi.fn();
    const gateway = new DemoGateway(resetChat);

    const transactions = await gateway.importStatement(new File(["sample"], "statement.csv"));

    expect(transactions).toHaveLength(10);
    expect(transactions.some((transaction) => transaction.labels.includes("duplicate"))).toBe(true);
    expect(resetChat).toHaveBeenCalledOnce();
  });

  it("returns the same analytics and clearly labels simulated chat answers", async () => {
    const gateway = new DemoGateway(() => {});

    const summary = await gateway.getSummary();
    const answer = await gateway.askChat("Сколько ушло на продукты?");

    expect(summary.byCategory.groceries).toBe(-3340);
    expect(summary.byMonth["2026-02"]).toBe(-25749);
    expect(answer.text).toContain(`3\u00a0340`);
    expect(answer.text).toContain("LLM не вызываются");
    expect(answer.steps?.[0].result).toEqual({ total: -3340 });
  });
});
