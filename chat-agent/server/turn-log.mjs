/**
 * Append-only per-turn telemetry logger (`chat-agent/turns.jsonl`) plus
 * lightweight macOS hardware snapshot reader (uses `tools/telemetry-latest.json`
 * when the background collector is running, or falls back to throttled
 * `tools/telemetry.py --once`).
 */
import { appendFile, readFile, rename, stat } from "node:fs/promises";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const execFileAsync = promisify(execFile);
const __dirname = dirname(fileURLToPath(import.meta.url));
const CHAT_ROOT = resolve(__dirname, "..");
const REPO_ROOT = resolve(CHAT_ROOT, "..");
const TURNS_LOG = resolve(CHAT_ROOT, "turns.jsonl");
const LATEST_PATH = resolve(REPO_ROOT, "tools", "telemetry-latest.json");
const TELEMETRY_PY = resolve(REPO_ROOT, "tools", "telemetry.py");
const MAX_LOG_BYTES = 25 * 1024 * 1024;

const THERMAL_RANK = { nominal: 0, fair: 1, serious: 2, critical: 3 };
const PRESSURE_RANK = { normal: 1, warn: 2, critical: 4 };

let cachedSnap = null;
let cachedAt = 0;
let inflight = null;

export async function getHwSnapshot({ maxAgeMs = 1500 } = {}) {
  const now = Date.now();
  if (cachedSnap && now - cachedAt < maxAgeMs) {
    return cachedSnap;
  }

  // Prefer fresh snapshot written by `tools/telemetry.py --daemon`
  try {
    const raw = await readFile(LATEST_PATH, "utf8");
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed.ts === "number" && now - parsed.ts * 1000 < 5000) {
      cachedSnap = { ...parsed, source: "daemon" };
      cachedAt = now;
      return cachedSnap;
    }
  } catch { /* daemon not running */ }

  // Deduplicated on-demand snapshot via `tools/telemetry.py --once`
  if (!inflight) {
    inflight = execFileAsync("python3", [TELEMETRY_PY, "--once"], { timeout: 1500 })
      .then(({ stdout }) => {
        const parsed = JSON.parse(stdout);
        cachedSnap = { ...parsed, source: "ondemand" };
        cachedAt = Date.now();
        return cachedSnap;
      })
      .catch(() => cachedSnap)
      .finally(() => {
        inflight = null;
      });
  }
  return inflight;
}

export function computeHwDelta(startHw, endHw) {
  if (!startHw && !endHw) return null;
  const out = {};

  const sRead = startHw?.llama?.disk_read_mb;
  const eRead = endHw?.llama?.disk_read_mb;
  if (typeof sRead === "number" && typeof eRead === "number" && startHw?.llama?.pid === endHw?.llama?.pid) {
    out.llama_disk_read_mb = Math.max(0, Math.round((eRead - sRead) * 10) / 10);
  }

  const sPi = startHw?.llama?.pageins;
  const ePi = endHw?.llama?.pageins;
  if (typeof sPi === "number" && typeof ePi === "number" && startHw?.llama?.pid === endHw?.llama?.pid) {
    out.llama_pageins = Math.max(0, ePi - sPi);
  }

  const ths = [startHw?.thermal, endHw?.thermal].filter((x) => x && x in THERMAL_RANK);
  if (ths.length) {
    out.thermal_max = ths.sort((a, b) => THERMAL_RANK[b] - THERMAL_RANK[a])[0];
  }

  const prs = [startHw?.mem?.pressure, endHw?.mem?.pressure].filter((x) => x && x in PRESSURE_RANK);
  if (prs.length) {
    out.pressure_max = prs.sort((a, b) => PRESSURE_RANK[b] - PRESSURE_RANK[a])[0];
  }

  const utils = [startHw?.gpu?.util_pct, endHw?.gpu?.util_pct].filter((x) => typeof x === "number");
  if (utils.length) out.gpu_util_max = Math.max(...utils);

  if (typeof endHw?.mem?.swap_used_mb === "number") out.swap_used_mb = endHw.mem.swap_used_mb;
  if (typeof endHw?.llama?.rss_gb === "number") out.llama_rss_gb = endHw.llama.rss_gb;

  return Object.keys(out).length ? out : null;
}

function previewPrompt(messages) {
  if (!Array.isArray(messages)) return "";
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m?.role !== "user") continue;
    let txt = "";
    if (typeof m.content === "string") {
      txt = m.content;
    } else if (Array.isArray(m.content)) {
      txt = m.content.filter((p) => p?.type === "text").map((p) => p.text || "").join(" ");
    }
    return txt.replace(/\s+/g, " ").trim().slice(0, 120);
  }
  return "";
}

export async function logTurnRecord({
  upstream,
  model,
  messages,
  opts,
  timings,
  elapsedMs,
  ttftMs,
  thinkMs,
  reasoningChars,
  contentChars,
  finishReason,
  cancelled,
  error,
  hwDelta,
}) {
  const now = Date.now();
  const pn = timings?.predicted_n || 0;
  const pm = timings?.predicted_ms || 0;
  const dn = timings?.draft_n || 0;
  const da = timings?.draft_n_accepted || 0;
  const steps = pn > 0 ? Math.max(1, pn - da) : 0;

  const rec = {
    ts: new Date(now).toISOString(),
    unix_ts: now / 1000,
    upstream,
    model,
    cancel_key: opts?.cancelKey || undefined,
    n_messages: Array.isArray(messages) ? messages.length : 0,
    has_system: Array.isArray(messages) && messages[0]?.role === "system",
    reasoning_profile: opts?.reasoningProfile || undefined,
    enable_thinking: opts?.extra?.chat_template_kwargs?.enable_thinking,
    temperature: opts?.temperature,
    prompt_preview: previewPrompt(messages),
    ttft_ms: ttftMs ?? undefined,
    think_ms: thinkMs || undefined,
    duration_ms: elapsedMs,
    prompt_n: timings?.prompt_n || 0,
    prompt_ms: timings?.prompt_ms ? Math.round(timings.prompt_ms * 10) / 10 : undefined,
    cache_n: timings?.cache_n || 0,
    prompt_tps: timings?.prompt_n > 0 && timings?.prompt_ms > 0
      ? Math.round((10000 * timings.prompt_n) / timings.prompt_ms) / 10
      : undefined,
    predicted_n: pn,
    predicted_ms: pm ? Math.round(pm * 10) / 10 : undefined,
    predicted_tps: pn > 0 && pm > 0 ? Math.round((10000 * pn) / pm) / 10 : undefined,
    draft_n: dn,
    draft_accepted: da,
    accept_pct: dn > 0 ? Math.round((1000 * da) / dn) / 10 : undefined,
    steps,
    steps_per_sec: steps > 0 && pm > 0 ? Math.round((10000 * steps) / pm) / 10 : undefined,
    ms_per_step: steps > 0 && pm > 0 ? Math.round((10 * pm) / steps) / 10 : undefined,
    tok_per_step: steps > 0 ? Math.round((100 * pn) / steps) / 100 : undefined,
    avg_gear: dn > 0 && steps > 0 ? Math.round((100 * dn) / steps) / 100 : undefined,
    gear_hist: timings?.gear_hist,
    reasoning_chars: reasoningChars || 0,
    content_chars: contentChars || 0,
    finish_reason: finishReason || undefined,
    cancelled: cancelled || undefined,
    error: error || undefined,
    hw_delta: hwDelta || undefined,
  };

  try {
    try {
      const st = await stat(TURNS_LOG);
      if (st.size >= MAX_LOG_BYTES) {
        await rename(TURNS_LOG, `${TURNS_LOG}.1`).catch(() => {});
      }
    } catch { /* file doesn't exist yet */ }
    await appendFile(TURNS_LOG, JSON.stringify(rec) + "\n", "utf8");
  } catch { /* non-fatal */ }
}
