import { Component } from "preact";
import { useMemo } from "preact/hooks";
import { renderMarkdownBlocks } from "../lib/markdown.js";

class MdBlock extends Component {
  shouldComponentUpdate(nextProps) {
    return nextProps.html !== this.props.html;
  }

  render({ html }) {
    return <div class="md-block" dangerouslySetInnerHTML={{ __html: html }} />;
  }
}

/**
 * Renders sanitized Markdown incrementally by cached block (O(1) DOM work per
 * streaming paint) and handles Copy-button clicks on fenced code blocks.
 */
export function MarkdownView({ text, className = "", streaming = false }) {
  const htmlBlocks = useMemo(() => renderMarkdownBlocks(text, streaming), [text, streaming]);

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
    <div class={`msg-md ${className}`.trim()} onClick={handleClick}>
      {htmlBlocks.map((html, i) => (
        <MdBlock key={i} html={html} />
      ))}
    </div>
  );
}
