import { useRef } from "preact/hooks";
import { DeploymentBar } from "../../components/DeploymentBar.jsx";

function readFileAsDataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export function Composer({
  value,
  onChange,
  attachments,
  onAttachmentsChange,
  streaming,
  deployments,
  activeDeployment,
  onSelectDeployment,
  onSend,
  onStop,
  onError,
}) {
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);

  const hasVision = Boolean(activeDeployment?.capabilities?.vision);
  const placeholder = !activeDeployment
    ? "No local LLM running — start with make serve or make translate"
    : activeDeployment.profile === "prefill"
      ? "Paste long context or prompt…"
      : "Message…";

  function resizeTextarea(el) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }

  async function addImageFiles(fileList) {
    if (!hasVision) {
      onError("Image input is not enabled on the active deployment (no --mmproj loaded).");
      return;
    }
    const added = [];
    for (const file of fileList) {
      if (!file.type.startsWith("image/")) continue;
      const dataUrl = await readFileAsDataURL(file);
      added.push({ dataUrl, mime: file.type, name: file.name || "pasted-image.png" });
    }
    if (added.length > 0) {
      onAttachmentsChange([...attachments, ...added]);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!streaming) onSend();
    }
  }

  async function handlePaste(e) {
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles = items
      .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (imgFiles.length > 0) {
      e.preventDefault();
      await addImageFiles(imgFiles);
    }
  }

  return (
    <footer class="input-bar">
      <div class="composer">
        {attachments.length > 0 && (
          <div class="attachment-preview">
            {attachments.map((att, idx) => (
              <div key={idx} class="att-item">
                <img src={att.dataUrl} alt={att.name} />
                <button
                  type="button"
                  class="att-remove"
                  title="Remove"
                  onClick={() => onAttachmentsChange(attachments.filter((_, i) => i !== idx))}
                >
                  ✕
                </button>
              </div>
            ))}
          </div>
        )}

        <div class="composer-row">
          {hasVision && (
            <>
              <button
                type="button"
                class="btn-attach"
                title="Attach image"
                onClick={() => fileInputRef.current?.click()}
              >
                +
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={async (e) => {
                  await addImageFiles(e.currentTarget.files || []);
                  e.currentTarget.value = "";
                }}
              />
            </>
          )}

          <textarea
            ref={textareaRef}
            class="msg-input"
            rows={1}
            placeholder={placeholder}
            value={value}
            onKeyDown={handleKeyDown}
            onPaste={handlePaste}
            onInput={(e) => {
              onChange(e.currentTarget.value);
              resizeTextarea(e.currentTarget);
            }}
          />

          <button
            type="button"
            class={`btn-send${streaming ? " streaming" : ""}`}
            disabled={!activeDeployment && !streaming}
            onClick={() => (streaming ? onStop() : onSend())}
          >
            {streaming ? "Stop" : "Send"}
          </button>
        </div>
      </div>

      <DeploymentBar
        deployments={deployments}
        activeDeployment={activeDeployment}
        onSelect={onSelectDeployment}
      />
    </footer>
  );
}
