// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest";

import { CLOSE_ABOUT_MESSAGE, initAbout } from "./about";

const el = (id: string) => document.getElementById(id) as HTMLElement;

function state() {
  return { label: el("about-toggle").textContent, about: !el("about").hidden, product: !el("product").hidden };
}

const PRODUCT = { label: "О проекте", about: false, product: true };
const ABOUT = { label: "Попробовать", about: true, product: false };

describe("initAbout", () => {
  beforeEach(() => {
    vi.stubGlobal("scrollTo", vi.fn());
    document.body.innerHTML = `
      <button id="about-toggle">О проекте</button>
      <iframe id="about" data-src="about:blank" hidden></iframe>
      <main id="product"><input id="field" /></main>`;
    initAbout();
  });

  it("кнопка открывает презентацию и возвращает страницу в прежнее состояние", () => {
    (el("field") as HTMLInputElement).value = "черновик";
    expect(el("about").hasAttribute("src")).toBe(false);

    el("about-toggle").click();
    expect(state()).toEqual(ABOUT);
    expect(el("about").getAttribute("src")).toBe("about:blank");

    el("about-toggle").click();
    expect(state()).toEqual(PRODUCT);
    expect((el("field") as HTMLInputElement).value).toBe("черновик");
  });

  it("кнопка на последнем слайде закрывает презентацию, чужие сообщения — нет", () => {
    const send = (origin: string, data: unknown) => window.dispatchEvent(new MessageEvent("message", { origin, data }));
    el("about-toggle").click();

    send("https://example.com", CLOSE_ABOUT_MESSAGE);
    send(window.location.origin, "другое");
    expect(state()).toEqual(ABOUT);

    send(window.location.origin, CLOSE_ABOUT_MESSAGE);
    expect(state()).toEqual(PRODUCT);
  });
});
