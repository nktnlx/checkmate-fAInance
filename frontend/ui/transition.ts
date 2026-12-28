export async function switchScreen(update: () => void | Promise<void>): Promise<void> {
  if (!document.startViewTransition) {
    await update();
    return;
  }

  const current = Array.from(document.querySelectorAll(".screen")).find((el) => el.getClientRects().length > 0);
  const top = current?.getBoundingClientRect().top ?? 0;
  document.documentElement.style.setProperty("--fold", `${window.innerHeight - top}px`);

  const transition = document.startViewTransition(update);
  transition.ready.catch(() => undefined);
  transition.finished.catch(() => undefined);
  await transition.updateCallbackDone;
}
