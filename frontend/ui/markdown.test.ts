// @vitest-environment jsdom
import { describe, expect, it } from "vitest";

import { renderMarkdown } from "./markdown";

describe("renderMarkdown", () => {
  it("рендерит базовую разметку (жирный текст, списки)", () => {
    const html = renderMarkdown("**Итого:**\n\n- Продукты: 5 000 ₽\n- Транспорт: 900 ₽");
    expect(html).toContain("<strong>Итого:</strong>");
    expect(html).toContain("<li>Продукты: 5 000 ₽</li>");
  });

  it("одиночный перенос строки превращается в <br> (ответы агента часто без пустой строки между абзацами)", () => {
    const html = renderMarkdown("Первая строка\nВторая строка");
    expect(html).toContain("<br>");
  });

  it("вырезает исполняемый HTML вместо того, чтобы доверять ответу агента", () => {
    const html = renderMarkdown("Привет<script>alert(1)</script> мир");
    expect(html).not.toContain("<script");
    expect(html).not.toContain("alert(1)");
  });

  it("вырезает обработчики событий из разрешённых тегов (XSS через атрибут)", () => {
    const html = renderMarkdown('<img src="x" onerror="alert(1)">');
    expect(html).not.toContain("onerror");
  });
});
