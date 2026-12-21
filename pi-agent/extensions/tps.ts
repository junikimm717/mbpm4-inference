/**
 * Footer throughput for the local llama-server.
 *
 * While a reply streams: live estimate ("~78 tok/s", counted from stream updates).
 * When it finishes: exact numbers from llama-server's `timings` block in the final stream chunk:
 *   decode tok/s · prefill tok/s (prompt tokens processed, cached tokens reused) · output tokens · draft acceptance
 * /tps shows the last turns and session averages. Set PI_TPS_DEBUG=<file> to log raw timings (for testing).
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { appendFileSync } from "node:fs";

const KEY = "tps";

interface Timings {
  cache_n?: number;
  prompt_n: number;
  prompt_ms: number;
  predicted_n: number;
  predicted_ms: number;
  draft_n?: number;
  draft_n_accepted?: number;
}

const fmt = (x: number) => (x >= 100 ? x.toFixed(0) : x.toFixed(1));

function describe(t: Timings): string {
  const parts: string[] = [];
  if (t.predicted_n > 0 && t.predicted_ms > 0) parts.push(`${fmt((1000 * t.predicted_n) / t.predicted_ms)} tok/s`);
  if (t.prompt_n > 0 && t.prompt_ms > 0) {
    const cached = t.cache_n ? `, ${t.cache_n} cached` : "";
    parts.push(`prefill ${fmt((1000 * t.prompt_n) / t.prompt_ms)} tok/s (${t.prompt_n} tok${cached})`);
  }
  parts.push(`${t.predicted_n} out`);
  if (t.draft_n) parts.push(`draft ${Math.round((100 * (t.draft_n_accepted ?? 0)) / t.draft_n)}%`);
  return parts.join(" · ");
}

function findTimings(data: unknown): Timings | undefined {
  if (!data || typeof data !== "object") return undefined;
  const d = data as Record<string, unknown>;
  const t = (d.timings ?? (d.chunk as Record<string, unknown> | undefined)?.timings) as Timings | undefined;
  return t && typeof t.predicted_n === "number" && typeof t.prompt_n === "number" ? t : undefined;
}

export default function (pi: ExtensionAPI) {
  const debugFile = process.env.PI_TPS_DEBUG;
  const history: Timings[] = [];
  let streamStart = 0;
  let updates = 0;
  let lastPaint = 0;

  pi.on("message_start", async (event) => {
    if (event.message.role !== "assistant") return;
    streamStart = 0;
    updates = 0;
  });

  pi.on("message_update", async (_event, ctx) => {
    const now = Date.now();
    if (streamStart === 0) streamStart = now; // first streamed token: excludes prefill time
    updates++;
    if (now - lastPaint < 300 || now - streamStart < 500) return;
    lastPaint = now;
    ctx.ui.setStatus(KEY, `~${fmt((1000 * updates) / (now - streamStart))} tok/s (live)`);
  });

  pi.on("provider_stream_event", async (event, ctx) => {
    const t = findTimings(event.data);
    if (!t) return;
    history.push(t);
    if (debugFile) appendFileSync(debugFile, JSON.stringify(t) + "\n");
    ctx.ui.setStatus(KEY, describe(t));
  });

  pi.registerCommand("tps", {
    description: "Show llama-server throughput for recent turns and the session",
    handler: async (_args, ctx) => {
      if (history.length === 0) {
        ctx.ui.notify("No timings yet (needs llama-server streaming responses).", "info");
        return;
      }
      const sum = (f: (t: Timings) => number) => history.reduce((a, t) => a + f(t), 0);
      const out = sum((t) => t.predicted_n);
      const outMs = sum((t) => t.predicted_ms);
      const pin = sum((t) => t.prompt_n);
      const pinMs = sum((t) => t.prompt_ms);
      const dn = sum((t) => t.draft_n ?? 0);
      const da = sum((t) => t.draft_n_accepted ?? 0);
      const lines = history.slice(-5).map((t, i, a) => `#${history.length - a.length + i + 1}: ${describe(t)}`);
      lines.push(
        `session (${history.length} turns): decode ${fmt((1000 * out) / Math.max(outMs, 1))} tok/s over ${out} tok` +
          (pin ? ` · prefill ${fmt((1000 * pin) / Math.max(pinMs, 1))} tok/s over ${pin} tok` : "") +
          (dn ? ` · draft ${Math.round((100 * da) / dn)}%` : ""),
      );
      ctx.ui.notify(lines.join("\n"), "info");
    },
  });
}
