/**
 * Streaming OpenAI-compatible SSE proxy to local llama-server deployments.
 */
import { createTurnTracker } from "./telemetry.mjs";
import { computeHwDelta, getHwSnapshot, logTurnRecord } from "./turn-log.mjs";

function parseUpstreamError(status, rawText) {
  try {
    const parsed = JSON.parse(rawText);
    const msg = parsed?.error?.message || (typeof parsed?.error === "string" ? parsed.error : null);
    if (msg) return `Upstream error (${status}): ${msg}`;
  } catch { /* non-JSON body */ }
  return `Upstream HTTP ${status}: ${rawText.slice(0, 600)}`;
}

export function createChatProxy({ resolveUpstream, defaultModel, saveSession }) {
  // Tracks active upstream requests by optional `opts.cancelKey` (e.g. "translate")
  // so a newer request synchronously aborts any superseded upstream request even
  // if the browser's TCP FIN hasn't been processed yet.
  const activeByKey = new Map();

  return async function proxyChatCompletion(
    req,
    res,
    messages,
    opts = {},
    { appendMsg = true, session = null, onBeforeErrorRollback = null } = {},
  ) {
    const targetUpstream = resolveUpstream(opts?.upstream);
    const cancelKey = opts?.cancelKey ? `${targetUpstream}|${opts.cancelKey}` : null;

    // Only pass sampling overrides when explicitly supplied so llama-server's
    // active deployment profile defaults (temperature, top_p, etc.) apply.
    const payload = {
      model: opts?.model || defaultModel,
      messages,
      stream: true,
      timings_per_token: true,
      ...opts?.extra,
    };
    if (opts?.maxTokens !== undefined) payload.max_tokens = opts.maxTokens;
    if (opts?.temperature !== undefined) payload.temperature = opts.temperature;
    if (opts?.topP !== undefined) payload.top_p = opts.topP;
    if (opts?.topK !== undefined) payload.top_k = opts.topK;
    if (opts?.minP !== undefined) payload.min_p = opts.minP;

    const t0 = Date.now();
    const startHwPromise = getHwSnapshot({ maxAgeMs: 400 }).catch(() => null);
    res.writeHead(200, {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache",
      "connection": "keep-alive",
      "x-accel-buffering": "no",
    });

    const abort = new AbortController();
    let reader = null;
    const cancelUpstream = () => {
      if (!abort.signal.aborted) abort.abort();
      if (reader) {
        reader.cancel().catch(() => {});
        reader = null;
      }
    };

    if (cancelKey) {
      const prev = activeByKey.get(cancelKey);
      if (prev) prev();
      activeByKey.set(cancelKey, cancelUpstream);
    }

    // Listen on `res` close (not `req` close, which fires once the POST body is read in Node 18+).
    res.on("close", () => {
      if (!res.writableEnded) cancelUpstream();
    });

    let upstream;
    try {
      upstream = await fetch(`${targetUpstream}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", "authorization": "Bearer local" },
        body: JSON.stringify(payload),
        signal: abort.signal,
      });
    } catch (e) {
      if (cancelKey && activeByKey.get(cancelKey) === cancelUpstream) {
        activeByKey.delete(cancelKey);
      }
      if (abort.signal.aborted) {
        if (!res.writableEnded) res.end();
        return;
      }
      if (onBeforeErrorRollback) await onBeforeErrorRollback();
      if (!res.writableEnded) {
        res.write(`event: error\ndata: ${JSON.stringify({ error: `Upstream unreachable (${targetUpstream}): ${e.message}` })}\n\n`);
        res.end();
      }
      return;
    }

    if (!upstream.ok) {
      if (cancelKey && activeByKey.get(cancelKey) === cancelUpstream) {
        activeByKey.delete(cancelKey);
      }
      const errText = await upstream.text().catch(() => upstream.statusText);
      if (onBeforeErrorRollback) await onBeforeErrorRollback();
      if (!res.writableEnded) {
        res.write(`event: error\ndata: ${JSON.stringify({ error: parseUpstreamError(upstream.status, errText) })}\n\n`);
        res.end();
      }
      return;
    }

    let fullText = "";
    let fullReasoning = "";
    let timings = null;
    const tracker = createTurnTracker();
    let finishReason = null;
    let streamError = null;
    let ttftMs = null;
    let thinkStart = null;
    let thinkEnd = null;

    reader = upstream.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, idx).replace(/\r$/, "");
          buf = buf.slice(idx + 1);
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw || raw === "[DONE]") continue;
          try {
            const chunk = JSON.parse(raw);
            if (chunk.error) {
              streamError = typeof chunk.error === "string"
                ? chunk.error
                : (chunk.error.message || JSON.stringify(chunk.error));
              if (!res.writableEnded) {
                res.write(`event: error\ndata: ${JSON.stringify({ error: streamError })}\n\n`);
              }
              continue;
            }
            const delta = chunk.choices?.[0]?.delta;
            if (delta?.reasoning_content || delta?.content) {
              const nowMs = Date.now();
              if (ttftMs === null) ttftMs = nowMs - t0;
              if (delta.reasoning_content) {
                if (thinkStart === null) thinkStart = nowMs;
                thinkEnd = nowMs;
                fullReasoning += delta.reasoning_content;
              }
              if (delta.content) {
                if (thinkStart !== null && thinkEnd === null) thinkEnd = nowMs;
                fullText += delta.content;
              }
              if (!res.writableEnded) res.write(`data: ${raw}\n\n`);
            }
            const t = chunk.timings || chunk.usage?.timings;
            if (t) {
              timings = t;
              const isThink = Boolean(delta?.reasoning_content || (fullReasoning && !fullText));
              tracker.onTimings(t, isThink);
            }
            const fr = chunk.choices?.[0]?.finish_reason;
            if (fr) finishReason = fr;
          } catch { /* ignore malformed chunk */ }
        }
      }
    } catch (e) {
      if (!abort.signal.aborted) {
        streamError = e.message;
        if (!res.writableEnded) {
          res.write(`event: error\ndata: ${JSON.stringify({ error: `Stream interrupted: ${e.message}` })}\n\n`);
        }
      }
    } finally {
      if (reader) {
        reader.cancel().catch(() => {});
        reader = null;
      }
      if (cancelKey && activeByKey.get(cancelKey) === cancelUpstream) {
        activeByKey.delete(cancelKey);
      }
    }

    const elapsed = Date.now() - t0;
    const thinkMs = thinkStart !== null && thinkEnd !== null ? Math.max(0, thinkEnd - thinkStart) : 0;
    const extra = tracker.finalize(Boolean(fullReasoning && !fullText));
    const [startHw, endHw] = await Promise.all([
      startHwPromise,
      getHwSnapshot({ maxAgeMs: 250 }).catch(() => null),
    ]);
    const hwDelta = computeHwDelta(startHw, endHw);
    const enrichedTimings = timings
      ? {
          ...timings,
          ...(extra.gear_hist ? { gear_hist: extra.gear_hist } : {}),
          ...(extra.series ? { series: extra.series } : {}),
          ...(hwDelta ? { hw_delta: hwDelta } : {}),
          ...(thinkMs > 0 ? { think_ms: thinkMs } : {}),
          elapsed_ms: elapsed,
          ttft_ms: ttftMs,
        }
      : { elapsed_ms: elapsed, ttft_ms: ttftMs, ...(hwDelta ? { hw_delta: hwDelta } : {}) };

    logTurnRecord({
      upstream: targetUpstream,
      model: payload.model,
      messages,
      opts,
      timings: enrichedTimings,
      elapsedMs: elapsed,
      ttftMs,
      thinkMs,
      reasoningChars: fullReasoning.length,
      contentChars: fullText.length,
      finishReason: abort.signal.aborted ? "aborted" : finishReason,
      cancelled: abort.signal.aborted,
      error: streamError,
      hwDelta,
    });

    if (session && appendMsg && (fullText || fullReasoning || !streamError)) {
      const asstMsg = {
        role: "assistant",
        content: fullText,
        timestamp: Date.now(),
        timings: enrichedTimings,
        finishReason: abort.signal.aborted ? "aborted" : finishReason,
      };
      if (fullReasoning) asstMsg.reasoning = fullReasoning;
      session.messages.push(asstMsg);
      await saveSession(session);
    }

    if (!res.writableEnded) {
      res.write(`event: meta\ndata: ${JSON.stringify({ timings: timings ? enrichedTimings : null, elapsed_ms: elapsed, ttft_ms: ttftMs, finish_reason: finishReason })}\n\n`);
      res.end();
    }
  };
}
