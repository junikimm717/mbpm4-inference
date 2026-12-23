export function ErrorBanner({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div class="error-wrap">
      <div class="error-banner">
        <span class="error-text">{message}</span>
        <button type="button" class="error-dismiss" onClick={onDismiss}>
          Dismiss
        </button>
      </div>
    </div>
  );
}
