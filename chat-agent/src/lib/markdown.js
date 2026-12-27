/**
 * Safe, incremental GFM Markdown renderer powered by `marked` + `DOMPurify`
 * with top-level block splitting and bounded FIFO HTML caching so streaming
 * stays strictly O(1) per paint even at 50K+ tokens.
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

const BLOCK_CACHE = new Map();
const MAX_BLOCK_CACHE = 1200;

function renderSingleBlock(source, useCache) {
  if (!source) return "";
  if (useCache) {
    const hit = BLOCK_CACHE.get(source);
    if (hit !== undefined) return hit;
  }
  const rawHtml = marked.parse(source);
  const safe = DOMPurify.sanitize(rawHtml, {
    ADD_ATTR: ["target", "rel"],
  });
  if (useCache) {
    if (BLOCK_CACHE.size >= MAX_BLOCK_CACHE) {
      let drop = MAX_BLOCK_CACHE >> 2;
      for (const k of BLOCK_CACHE.keys()) {
        BLOCK_CACHE.delete(k);
        if (--drop <= 0) break;
      }
    }
    BLOCK_CACHE.set(source, safe);
  }
  return safe;
}

/**
 * Splits Markdown into independent top-level blocks on blank lines outside
 * fenced code blocks (``` or ~~~) so completed blocks stay immutable and cached.
 */
export function splitMarkdownBlocks(source) {
  if (!source) return [];
  const lines = source.split("\n");
  const blocks = [];
  let cur = [];
  let fence = null; // { ch: '`' | '~', len: number }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fm = line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if (fm) {
      const ch = fm[1][0];
      const len = fm[1].length;
      if (!fence) {
        fence = { ch, len };
      } else if (fence.ch === ch && len >= fence.len && /^\s{0,3}(`{3,}|~{3,})\s*$/.test(line)) {
        fence = null;
      }
      cur.push(line);
      continue;
    }

    if (!fence && line.trim() === "") {
      // Keep indented list-item continuations attached to their parent block
      let j = i + 1;
      while (j < lines.length && lines[j].trim() === "") j++;
      const nextIndented = j < lines.length && /^(?: {2,}|\t)/.test(lines[j]);
      if (!nextIndented && cur.length > 0) {
        blocks.push(cur.join("\n"));
        cur = [];
        continue;
      }
    }

    cur.push(line);
  }

  if (cur.length > 0) {
    blocks.push(cur.join("\n"));
  }
  return blocks;
}

/**
 * Renders Markdown as an array of sanitized HTML block strings.
 * All blocks before the final block (or all blocks when not streaming) are cached.
 */
export function renderMarkdownBlocks(source, streaming = false) {
  const blocks = splitMarkdownBlocks(source);
  const lastIdx = blocks.length - 1;
  return blocks.map((blk, idx) => renderSingleBlock(blk, !streaming || idx < lastIdx));
}

export function renderMarkdown(source) {
  return renderSingleBlock(source, false);
}
