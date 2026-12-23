/**
 * Session list sidebar for ChatWorkspace.
 */
export function Sidebar({
  sessions,
  currentId,
  temporary,
  activeDeployment,
  guiError,
  onNewChat,
  onTempChat,
  onSelectSession,
  onDeleteSession,
}) {
  const statusClass = guiError || !activeDeployment ? "err" : "ok";
  const statusText = guiError
    ? "gui server offline"
    : activeDeployment
      ? `${activeDeployment.portLabel} · ${activeDeployment.profile || "ready"}${activeDeployment.capabilities?.vision ? " · vision" : ""}`
      : "offline";

  return (
    <aside class="sidebar">
      <div class="sidebar-header">
        <button type="button" class="sb-btn primary" onClick={onNewChat} title="New chat">
          New chat
        </button>
        <button
          type="button"
          class={`sb-btn${temporary ? " active" : ""}`}
          onClick={onTempChat}
          title="Temporary chat (not saved)"
        >
          Temp
        </button>
      </div>

      <div class="sidebar-body">
        <div class="session-list">
          {sessions.map((s) => {
            const isActive = !temporary && s.id === currentId;
            return (
              <div
                key={s.id}
                class={`session-item${isActive ? " active" : ""}`}
                onClick={() => onSelectSession(s.id)}
              >
                <div class="si-info">
                  <div class="si-title">{s.title}</div>
                </div>
                <button
                  type="button"
                  class="si-delete"
                  title="Delete"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteSession(s.id);
                  }}
                >
                  ✕
                </button>
              </div>
            );
          })}
        </div>
      </div>

      <div class="sidebar-footer">
        <span class={`status-dot ${statusClass}`} />
        <span class="status-label">{statusText}</span>
      </div>
    </aside>
  );
}
