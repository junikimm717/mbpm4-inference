import { useEffect, useRef, useState } from "preact/hooks";

const STREAM_WINDOW_CHARS = 6000;

/**
 * Collapsible reasoning block.
 * - While streaming: stays O(1) by rendering only the trailing ~6K characters
 *   inside a fixed-height scrollable box (so 40K+ tokens of thinking never
 *   triggers 140KB full-page layout reflows).
 * - When completed: collapsed by default and lazily mounts the full reasoning
 *   text only when opened.
 */
export function ThinkingBlock({ text, streaming = false, hasAnswer = false, thinkMs = null }) {
  const [open, setOpen] = useState(streaming);
  const bodyRef = useRef(null);

  useEffect(() => {
    if (!streaming) setOpen(false);
  }, [streaming]);

  let displayText = text || "";
  let hiddenChars = 0;
  if (streaming && displayText.length > STREAM_WINDOW_CHARS) {
    let cut = displayText.length - STREAM_WINDOW_CHARS;
    const nl = displayText.indexOf("\n", cut);
    if (nl !== -1 && nl < cut + 300) cut = nl + 1;
    hiddenChars = cut;
    displayText = displayText.slice(cut);
  }

  useEffect(() => {
    if (!streaming || !open) return;
    const el = bodyRef.current;
    if (!el) return;
    // Keep the inner reasoning viewport pinned to bottom unless user scrolled up inside it
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (dist < 80) el.scrollTop = el.scrollHeight;
  }, [displayText, streaming, open]);

  if (!text) return null;

  const durLabel = thinkMs && thinkMs >= 1000
    ? ` (${(thinkMs / 1000).toFixed(1)}s)`
    : text.length >= 2000
      ? ` (${(text.length / 1000).toFixed(1)}K chars)`
      : "";
  const summary = streaming
    ? (hasAnswer ? "Thought process" : `Thinking… (${(text.length / 1000).toFixed(1)}K chars)`)
    : `Thought process${durLabel}`;

  return (
    <details
      class={`msg-reasoning${streaming ? " streaming" : ""}`}
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>{summary}</summary>
      {open && (
        <div class="msg-reasoning-text" ref={bodyRef}>
          {hiddenChars > 0 && (
            <div class="msg-reasoning-trunc">
              … {(hiddenChars / 1000).toFixed(1)}K earlier chars hidden while streaming (expand after completion to view all) …
            </div>
          )}
          {displayText}
        </div>
      )}
    </details>
  );
}
