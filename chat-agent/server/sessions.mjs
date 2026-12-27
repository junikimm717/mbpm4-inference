/**
 * File-backed JSON session persistence under chat-agent/sessions/.
 */
import { readFile, writeFile, mkdir, readdir, unlink } from "node:fs/promises";
import { join } from "node:path";

export function validId(id) {
  return typeof id === "string" && /^[a-zA-Z0-9_-]{1,128}$/.test(id);
}

export function extractText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((p) => p?.type === "text" && p.text)
      .map((p) => p.text)
      .join(" ");
  }
  return "";
}

export function maybeAutoTitle(session, content) {
  if (session.title && session.title !== "New chat") return;
  const txt = extractText(content).replace(/\s+/g, " ").trim();
  if (!txt) return;
  session.title = txt.length > 48 ? `${txt.slice(0, 48).trimEnd()}…` : txt;
}

export function createSessionStore(sessionsDir) {
  async function init() {
    await mkdir(sessionsDir, { recursive: true });
  }

  function newSession(overrides = {}) {
    const id = `chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    return {
      id,
      title: overrides.title || "New chat",
      created: Date.now(),
      updated: Date.now(),
      messages: Array.isArray(overrides.messages) ? overrides.messages : [],
      system: overrides.system || "",
      reasoningProfile: overrides.reasoningProfile === "direct" ? "direct" : "thinking",
    };
  }

  async function list() {
    const files = await readdir(sessionsDir);
    const sessions = [];
    for (const f of files) {
      if (!f.endsWith(".json")) continue;
      try {
        const s = JSON.parse(await readFile(join(sessionsDir, f), "utf8"));
        sessions.push({
          id: s.id,
          title: s.title || "(untitled)",
          updated: s.updated,
          msgCount: (s.messages || []).length,
        });
      } catch { /* skip corrupt */ }
    }
    sessions.sort((a, b) => (b.updated || 0) - (a.updated || 0));
    return sessions;
  }

  async function load(id) {
    if (!validId(id)) throw new Error("invalid session id");
    return JSON.parse(await readFile(join(sessionsDir, `${id}.json`), "utf8"));
  }

  async function save(session) {
    if (!validId(session.id)) throw new Error("invalid session id");
    session.updated = Date.now();
    await writeFile(join(sessionsDir, `${session.id}.json`), JSON.stringify(session, null, 2), "utf8");
  }

  async function remove(id) {
    if (!validId(id)) throw new Error("invalid session id");
    try {
      await unlink(join(sessionsDir, `${id}.json`));
    } catch { /* already gone */ }
  }

  return { init, newSession, list, load, save, remove };
}
