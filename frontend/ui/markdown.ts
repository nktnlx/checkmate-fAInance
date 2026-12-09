import DOMPurify from "dompurify";
import { marked } from "marked";

marked.setOptions({ breaks: true, gfm: true });

// Ответ агента — не доверенный текст (в конечном счёте produced по данным
// выписки, включая merchant/description — см. system_prompt.md), поэтому
// санитизируем результат marked перед вставкой через innerHTML, а не просто
// доверяем его разметке.
export function renderMarkdown(text: string): string {
  const html = marked.parse(text, { async: false }) as string;
  return DOMPurify.sanitize(html);
}
