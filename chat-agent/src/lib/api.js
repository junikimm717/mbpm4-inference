/**
 * HTTP + Server-Sent Events client for the local chat-agent backend.
 */

async function requestJSON(url, init = {}) {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.error) msg = body.error;
    } catch { /* fallback */ }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  getHealth: () => requestJSON("/api/health"),

  getTelemetry: () => requestJSON("/api/telemetry"),

  listSessions: () => requestJSON("/api/sessions"),

  getSession: (id) => requestJSON(`/api/sessions/${encodeURIComponent(id)}`),

  createSession: (payload = {}) =>
    requestJSON("/api/sessions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    }),

  updateSession: (id, patch) =>
    requestJSON(`/api/sessions/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(patch),
    }),

  deleteSession: (id) =>
    requestJSON(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),

  revertSession: (id, keepMessages) =>
    requestJSON(`/api/sessions/${encodeURIComponent(id)}/revert`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ keepMessages }),
    }),

  editMessageOnly: (id, idx, content) =>
    requestJSON(`/api/sessions/${encodeURIComponent(id)}/edit/${idx}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ content, retrigger: false }),
    }),
};

/**
 * Consumes an SSE stream from one of the chat-agent streaming endpoints.
 * Calls `onDelta({ text, reasoning, timings })`, `onMeta(meta)`, and `onError(message)`.
 */
export async function streamSSE(url, payload, { signal, onDelta, onMeta, onError } = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    let errMsg = `HTTP ${res.status}`;
    try {
      const parsed = await res.json();
      if (parsed?.error) errMsg = parsed.error;
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) errMsg = `HTTP ${res.status}: ${txt}`;
    }
    throw new Error(errMsg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let currentEvent = "message";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });

    let idx;
    while ((idx = buf.indexOf("\n")) !== -1) {
      const line = buf.slice(0, idx).replace(/\r$/, "");
      buf = buf.slice(idx + 1);

      if (line === "") {
        currentEvent = "message";
        continue;
      }
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
        continue;
      }
      if (!line.startsWith("data:")) continue;

      const raw = line.slice(5).trim();
      if (!raw || raw === "[DONE]") continue;

      let chunk;
      try {
        chunk = JSON.parse(raw);
      } catch {
        continue;
      }

      if (currentEvent === "error" || chunk.error) {
        const msg = typeof chunk.error === "string"
          ? chunk.error
          : (chunk.error?.message || JSON.stringify(chunk.error || chunk));
        onError?.(msg);
        continue;
      }

      if (currentEvent === "meta") {
        onMeta?.(chunk);
        continue;
      }

      const delta = chunk.choices?.[0]?.delta;
      const timings = chunk.timings || chunk.usage?.timings || null;
      if (delta?.content || delta?.reasoning_content || timings) {
        onDelta?.({
          content: delta?.content || "",
          reasoning: delta?.reasoning_content || "",
          timings,
        });
      }
    }
  }
}
