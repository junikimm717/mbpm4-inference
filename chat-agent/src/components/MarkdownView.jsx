import { useMemo } from "preact/hooks";
import { renderMarkdown } from "../lib/markdown.js";

/**
 * Renders sanitized Markdown and handles Copy-button clicks on fenced code blocks.
 */
export function MarkdownView({ text, className = "" }) {
  const html = useMemo(() => renderMarkdown(text), [text]);

  async function handleClick(e) {
    const btn = e.target.closest?.(".code-copy");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent ?? "";
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "Copied";
      setTimeout(() => {
        btn.textContent = "Copy";
      }, 1400);
    } catch { /* clipboard denied */ }
  }

  return (
    <div
      class={`msg-md ${className}`.trim()}
      onClick={handleClick}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
