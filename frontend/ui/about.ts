import { switchScreen } from "./transition";

export const CLOSE_ABOUT_MESSAGE = "checkmate:close-about";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} не найден в разметке`);
  return el as T;
}

export function initAbout(): void {
  const toggle = byId<HTMLButtonElement>("about-toggle");
  const frame = byId<HTMLIFrameElement>("about");
  const product = byId<HTMLElement>("product");
  let productScroll = 0;
  let isOpen = false;

  function load(): void {
    if (!frame.hasAttribute("src")) frame.src = frame.dataset.src ?? "";
  }

  function setOpen(open: boolean): void {
    if (open === isOpen) return;
    isOpen = open;
    if (open) load();
    void switchScreen(render);
  }

  function render(): void {
    const open = isOpen;
    if (open === !frame.hidden) return;
    if (open) productScroll = window.scrollY;
    frame.hidden = !open;
    product.hidden = open;
    toggle.textContent = open ? "Попробовать" : "О проекте";
    window.scrollTo(0, open ? 0 : productScroll);
    if (open) frame.focus();
    else toggle.focus({ preventScroll: true });
  }

  toggle.addEventListener("click", () => setOpen(!isOpen));
  toggle.addEventListener("pointerenter", load);
  window.addEventListener("message", (event) => {
    if (event.origin === window.location.origin && event.data === CLOSE_ABOUT_MESSAGE) setOpen(false);
  });
}
