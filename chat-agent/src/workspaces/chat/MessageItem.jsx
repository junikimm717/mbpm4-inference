import { useState, useRef, useEffect } from "preact/hooks";
import { extractPlainText, extractImages } from "../../lib/format.js";
import { MarkdownView } from "../../components/MarkdownView.jsx";
import { ThinkingBlock } from "../../components/ThinkingBlock.jsx";
import { MetricsLine } from "../../components/MetricsLine.jsx";
import { TurnCharts } from "../../components/TurnCharts.jsx";

export function MessageItem({
  message,
  index,
  total,
  streaming,
  onImageClick,
  onSaveEdit,
  onRegenerate,
  onRevert,
  onDelete,
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [copied, setCopied] = useState(false);
  const [chartMetric, setChartMetric] = useState(null);
  const editRef = useRef(null);

  const toggleChart = (key) => {
    setChartMetric((cur) => (cur === key ? null : key));
  };

  const plainText = extractPlainText(message.content);
  const images = extractImages(message.content);
  const isUser = message.role === "user";
  const isLast = index === total - 1;

  useEffect(() => {
    if (editing && editRef.current) {
      const el = editRef.current;
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 260)}px`;
      el.focus();
    }
  }, [editing]);

  function startEdit() {
    setDraft(plainText);
    setEditing(true);
  }

  function buildEditedContent() {
    const trimmed = draft.trim();
    if (Array.isArray(message.content)) {
      const keptImages = message.content.filter((p) => p.type === "image_url");
      return trimmed ? [{ type: "text", text: trimmed }, ...keptImages] : keptImages;
    }
    return trimmed;
  }

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(plainText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch { /* clipboard denied */ }
  }

  return (
    <div class="msg" data-role={message.role}>
      <div class="msg-body">
        {message.edited && <div class="msg-edited-note">edited</div>}

        {editing ? (
          <div>
            <textarea
              ref={editRef}
              class="msg-edit-area"
              rows={4}
              value={draft}
              onInput={(e) => {
                setDraft(e.currentTarget.value);
                e.currentTarget.style.height = "auto";
                e.currentTarget.style.height = `${Math.min(e.currentTarget.scrollHeight, 260)}px`;
              }}
            />
            <div class="msg-edit-controls">
              {isUser && (
                <button
                  type="button"
                  class="primary"
                  onClick={() => {
                    const updated = buildEditedContent();
                    setEditing(false);
                    onSaveEdit(index, updated, true);
                  }}
                >
                  Save &amp; resend
                </button>
              )}
              <button
                type="button"
                class={isUser ? "" : "primary"}
                onClick={() => {
                  const updated = buildEditedContent();
                  setEditing(false);
                  onSaveEdit(index, updated, false);
                }}
              >
                Save
              </button>
              <button type="button" onClick={() => setEditing(false)}>
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <>
            {images.length > 0 && (
              <div class="msg-images">
                {images.map((src, i) => (
                  <img key={i} src={src} alt="" onClick={() => onImageClick(src)} />
                ))}
              </div>
            )}

            {message.reasoning && (
              <ThinkingBlock
                text={message.reasoning}
                thinkMs={message.timings?.think_ms}
              />
            )}

            {isUser ? (
              <div class="msg-text">{plainText}</div>
            ) : (
              <MarkdownView text={plainText} className="msg-text" />
            )}
          </>
        )}
      </div>

      {!editing && (
        <div class="msg-footer">
          {!isUser ? (
            <MetricsLine
              timings={message.timings}
              finishReason={message.finishReason}
              chartMetric={chartMetric}
              onToggleChart={toggleChart}
            />
          ) : (
            <div class="msg-meta" />
          )}

          <div class="msg-actions">
            {!isUser && (
              <button type="button" onClick={handleCopy}>
                {copied ? "Copied" : "Copy"}
              </button>
            )}
            <button type="button" disabled={streaming} onClick={startEdit}>
              Edit
            </button>
            {!isUser && isLast && (
              <button type="button" disabled={streaming} onClick={() => onRegenerate(index)}>
                Regenerate
              </button>
            )}
            {index < total - 1 && (
              <button type="button" class="danger" disabled={streaming} onClick={() => onRevert(index)}>
                Revert here
              </button>
            )}
            {isLast && isUser && (
              <button type="button" class="danger" disabled={streaming} onClick={() => onDelete(index)}>
                Delete
              </button>
            )}
          </div>
        </div>
      )}

      {!editing && !isUser && chartMetric && (
        <TurnCharts
          timings={message.timings}
          activeMetric={chartMetric}
          onSelectMetric={setChartMetric}
          onClose={() => setChartMetric(null)}
        />
      )}
    </div>
  );
}
