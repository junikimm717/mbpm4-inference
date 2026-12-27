/**
 * chat-agent HTTP server — serves the built Preact frontend (`dist/`) and the
 * local session / deployment / streaming proxy API.
 */
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { dirname, resolve, sep, extname } from "node:path";
import { fileURLToPath } from "node:url";

import { parseUpstreams, probeAllUpstreams } from "./deployments.mjs";
import { createSessionStore, validId, maybeAutoTitle } from "./sessions.mjs";
import { createChatProxy } from "./proxy.mjs";
import { getHwSnapshot } from "./turn-log.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const DIST_DIR = resolve(ROOT, "dist");
const SESSIONS_DIR = resolve(ROOT, "sessions");

const PORT = Number(process.argv[2] || process.env.GUI_PORT || 8180);
const UPSTREAMS = parseUpstreams(process.env);
const DEFAULT_UPSTREAM = UPSTREAMS[0];
const DEFAULT_MODEL = process.env.GUI_MODEL || "qwen4-35b-a3b-uncensored";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

function resolveUpstream(requested) {
  if (requested) {
    const norm = String(requested).replace(/\/+$/, "");
    if (UPSTREAMS.includes(norm)) return norm;
  }
  return DEFAULT_UPSTREAM;
}

async function readJSON(req) {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const raw = Buffer.concat(chunks);
  return raw.length === 0 ? {} : JSON.parse(raw.toString("utf8"));
}

function sendJSON(res, body, status = 200) {
  const s = JSON.stringify(body);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(s),
  });
  res.end(s);
}

async function serveStatic(res, urlPath) {
  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const file = resolve(DIST_DIR, rel);
  if (file !== DIST_DIR && !file.startsWith(DIST_DIR + sep)) {
    res.writeHead(403);
    res.end("forbidden");
    return;
  }
  try {
    const buf = await readFile(file);
    const mime = MIME[extname(file)] || "application/octet-stream";
    res.writeHead(200, { "content-type": mime, "content-length": buf.length });
    res.end(buf);
  } catch {
    res.writeHead(404, { "content-type": "text/plain; charset=utf-8" });
    res.end("Not found (if dist/ is missing, run `npm --prefix chat-agent run build`)");
  }
}

function toApiMessages(session) {
  const sysMsg = session.system ? [{ role: "system", content: session.system }] : [];
  const history = session.messages
    .filter((m) => m.content !== undefined && m.content !== null)
    .map((m) => ({ role: m.role, content: m.content }));
  return [...sysMsg, ...history];
}

const sessions = createSessionStore(SESSIONS_DIR);
await sessions.init();

const proxyChat = createChatProxy({
  resolveUpstream,
  defaultModel: DEFAULT_MODEL,
  saveSession: sessions.save,
});

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://localhost:${PORT}`);
    const method = req.method;
    const path = url.pathname;

    // ── Health & deployments ────────────────────────────────────────────
    if (path === "/api/health" && method === "GET") {
      return sendJSON(res, await probeAllUpstreams(UPSTREAMS, DEFAULT_MODEL));
    }

    if (path === "/api/telemetry" && method === "GET") {
      const snap = await getHwSnapshot({ maxAgeMs: 1500 });
      return sendJSON(res, snap || { ok: false });
    }

    // ── Stateless stream (temporary chat, translation workspace, etc.) ──
    if (path === "/api/chat/stream" && method === "POST") {
      const body = await readJSON(req);
      if (!Array.isArray(body.messages) || body.messages.length === 0) {
        return sendJSON(res, { error: "missing messages" }, 400);
      }
      const sysMsg = body.system ? [{ role: "system", content: body.system }] : [];
      const history = body.messages
        .filter((m) => m && m.role && m.content !== undefined && m.content !== null)
        .map((m) => ({ role: m.role, content: m.content }));
      if (history.length === 0) return sendJSON(res, { error: "empty messages" }, 400);
      return proxyChat(req, res, [...sysMsg, ...history], body.opts, { appendMsg: false });
    }

    // ── Sessions CRUD ───────────────────────────────────────────────────
    if (path === "/api/sessions" && method === "GET") {
      return sendJSON(res, await sessions.list());
    }

    if ((path === "/api/sessions" || path === "/api/sessions/new") && method === "POST") {
      const body = await readJSON(req);
      const session = sessions.newSession({
        title: body.title,
        system: body.system,
        messages: body.messages,
        reasoningProfile: body.reasoningProfile,
      });
      await sessions.save(session);
      return sendJSON(res, session, 201);
    }

    const msgMatch = path.match(/^\/api\/sessions\/([^/]+)\/messages$/);
    if (msgMatch && method === "POST") {
      const id = msgMatch[1];
      if (!validId(id)) return sendJSON(res, { error: "invalid session id" }, 400);
      const body = await readJSON(req);
      if (body.content === undefined || body.content === null || body.content === "") {
        return sendJSON(res, { error: "missing message content" }, 400);
      }

      let session;
      try { session = await sessions.load(id); }
      catch { session = sessions.newSession(); session.id = id; }

      const prevTitle = session.title;
      const prevLen = session.messages.length;
      if (body.system !== undefined) session.system = body.system;
      if (body.reasoningProfile === "thinking" || body.reasoningProfile === "direct") {
        session.reasoningProfile = body.reasoningProfile;
      }
      maybeAutoTitle(session, body.content);
      session.messages.push({ role: "user", content: body.content, timestamp: Date.now() });
      await sessions.save(session);

      const rollback = async () => {
        session.messages = session.messages.slice(0, prevLen);
        session.title = prevTitle;
        await sessions.save(session);
      };

      return proxyChat(req, res, toApiMessages(session), body.opts, {
        appendMsg: true,
        session,
        onBeforeErrorRollback: rollback,
      });
    }

    const compMatch = path.match(/^\/api\/sessions\/([^/]+)\/complete$/);
    if (compMatch && method === "POST") {
      const id = compMatch[1];
      if (!validId(id)) return sendJSON(res, { error: "invalid session id" }, 400);
      const body = await readJSON(req);
      let session;
      try { session = await sessions.load(id); }
      catch { return sendJSON(res, { error: "not found" }, 404); }
      return proxyChat(req, res, toApiMessages(session), body.opts, { appendMsg: true, session });
    }

    const editMatch = path.match(/^\/api\/sessions\/([^/]+)\/edit\/(\d+)$/);
    if (editMatch && method === "POST") {
      const id = editMatch[1];
      const msgIdx = Number(editMatch[2]);
      if (!validId(id)) return sendJSON(res, { error: "invalid session id" }, 400);
      const body = await readJSON(req);

      let session;
      try { session = await sessions.load(id); }
      catch { return sendJSON(res, { error: "not found" }, 404); }
      if (msgIdx < 0 || msgIdx >= session.messages.length) {
        return sendJSON(res, { error: "msg index out of range" }, 400);
      }

      if (body.content !== undefined) {
        session.messages[msgIdx].content = body.content;
        session.messages[msgIdx].edited = true;
      }
      if (body.retrigger) {
        session.messages = session.messages.slice(0, msgIdx + 1);
      }
      await sessions.save(session);

      if (!body.retrigger) return sendJSON(res, session);
      return proxyChat(req, res, toApiMessages(session), body.opts, { appendMsg: true, session });
    }

    const revMatch = path.match(/^\/api\/sessions\/([^/]+)\/revert$/);
    if (revMatch && method === "POST") {
      const id = revMatch[1];
      if (!validId(id)) return sendJSON(res, { error: "invalid session id" }, 400);
      const body = await readJSON(req);
      let session;
      try { session = await sessions.load(id); }
      catch { return sendJSON(res, { error: "not found" }, 404); }

      if (typeof body.keepMessages === "number" && Number.isFinite(body.keepMessages)) {
        const n = Math.max(0, Math.min(session.messages.length, Math.floor(body.keepMessages)));
        session.messages = session.messages.slice(0, n);
      } else if (body.messageId) {
        const idx = session.messages.findIndex((m) => m.id === body.messageId);
        session.messages = idx >= 0 ? session.messages.slice(0, idx + 1) : session.messages;
      }
      await sessions.save(session);
      return sendJSON(res, session);
    }

    const idMatch = path.match(/^\/api\/sessions\/([^/]+)$/);
    if (idMatch) {
      const id = idMatch[1];
      if (!validId(id)) return sendJSON(res, { error: "invalid session id" }, 400);

      if (method === "GET") {
        try { return sendJSON(res, await sessions.load(id)); }
        catch { return sendJSON(res, { error: "not found" }, 404); }
      }
      if (method === "PATCH" || method === "PUT") {
        try {
          const session = await sessions.load(id);
          const body = await readJSON(req);
          if (body.title !== undefined) session.title = body.title;
          if (body.system !== undefined) session.system = body.system;
          if (body.reasoningProfile === "thinking" || body.reasoningProfile === "direct") {
            session.reasoningProfile = body.reasoningProfile;
          }
          await sessions.save(session);
          return sendJSON(res, session);
        } catch {
          return sendJSON(res, { error: "not found" }, 404);
        }
      }
      if (method === "DELETE") {
        await sessions.remove(id);
        return sendJSON(res, { ok: true });
      }
    }

    // ── Built frontend assets ───────────────────────────────────────────
    return serveStatic(res, path);
  } catch (e) {
    if (!res.headersSent) {
      return sendJSON(res, { error: e.message || "internal server error" }, 500);
    }
    if (!res.writableEnded) res.end();
  }
});

server.listen(PORT, () => {
  console.log(`chat-agent listening on http://localhost:${PORT}  (upstreams: ${UPSTREAMS.join(", ")})`);
});
