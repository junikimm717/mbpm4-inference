/**
 * Safe GFM Markdown renderer powered by `marked` + `DOMPurify`.
 */
import { Marked } from "marked";
import DOMPurify from "dompurify";

const renderer = {
  code({ text, lang }) {
    const safeLang = (lang || "").replace(/[^a-zA-Z0-9_+#.-]/g, "");
    const escaped = text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    return (
      `<div class="code-block">` +
      `<div class="code-head">` +
      `<span class="code-lang">${safeLang || "code"}</span>` +
      `<button type="button" class="code-copy">Copy</button>` +
      `</div>` +
      `<pre><code>${escaped}</code></pre>` +
      `</div>`
    );
  },
  table(token) {
    const headerCells = token.header
      .map((cell) => `<th>${this.parser.parseInline(cell.tokens)}</th>`)
      .join("");
    const rows = token.rows
      .map(
        (row) =>
          `<tr>${row.map((cell) => `<td>${this.parser.parseInline(cell.tokens)}</td>`).join("")}</tr>`,
      )
      .join("");
    return `<div class="table-wrap"><table><thead><tr>${headerCells}</tr></thead><tbody>${rows}</tbody></table></div>`;
  },
  link({ href, title, tokens }) {
    const label = this.parser.parseInline(tokens);
    const safeHref = /^https?:\/\/|^mailto:/i.test(href || "") ? href : "#";
    const titleAttr = title ? ` title="${title.replace(/"/g, "&quot;")}"` : "";
    return `<a href="${safeHref}" target="_blank" rel="noopener noreferrer"${titleAttr}>${label}</a>`;
  },
};

const marked = new Marked({
  gfm: true,
  breaks: true,
  renderer,
});

export function renderMarkdown(source) {
  if (!source) return "";
  const rawHtml = marked.parse(source);
  return DOMPurify.sanitize(rawHtml, {
    ADD_ATTR: ["target", "rel"],
  });
}
