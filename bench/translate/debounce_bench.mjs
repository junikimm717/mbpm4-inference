/**
 * Live-server benchmark comparing fixed vs adaptive debouncing strategies
 * across realistic user typing speeds against the local translate server (:8080).
 *
 * Metrics:
 *   - wait_ttft_ms : ms from user's FINAL keystroke until FIRST token of final translation
 *   - wait_done_ms : ms from user's FINAL keystroke until COMPLETE final translation
 *   - preview_cov  : % of typing duration where user already sees non-empty live preview
 *   - reqs         : total HTTP requests fired
 *   - aborts       : requests aborted mid-flight (wasted work)
 *   - cache_hit    : final request KV cache_n / prompt_n (%)
 *   - gpu_ms       : total server compute time spent (prompt_ms + predicted_ms)
 */

const BASE_URL = process.env.TRANSLATE_URL || "http://127.0.0.1:8080/v1";
const MODEL = process.env.TRANSLATE_MODEL || "qwen4-35b-a3b-uncensored";
const SYS_PROMPT =
  "You are a professional translator. Translate the user's text into the requested " +
  "target language accurately and naturally, preserving tone, idioms, and register. " +
  "Output ONLY the translation—no explanations, notes, or surrounding quotes.";

// Deterministic PRNG (mulberry32) so every strategy sees identical keystroke timestamps.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function logNormal(rand, median, sigma) {
  const u1 = Math.max(rand(), 1e-6);
  const u2 = rand();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.round(median * Math.exp(sigma * z));
}

/**
 * Generates a realistic keystroke trace: [{ t, text, inputType }]
 */
function buildTypingTrace(text, profile, seed) {
  const rand = mulberry32(seed);
  const events = [];

  if (profile.kind === "paste_then_edit") {
    // User pastes a draft sentence, pauses 450ms, then adds a final clause.
    const splitIdx = text.lastIndexOf(",");
    const base = splitIdx > 0 ? text.slice(0, splitIdx) : text.slice(0, Math.floor(text.length * 0.7));
    const tail = text.slice(base.length);
    let t = 0;
    events.push({ t, text: base, inputType: "insertFromPaste" });
    t += 450;
    let cur = base;
    for (const ch of tail) {
      t += logNormal(rand, 130, 0.25);
      cur += ch;
      events.push({ t, text: cur, inputType: "insertText" });
    }
    return events;
  }

  let t = 0;
  let cur = "";
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const prev = i > 0 ? text[i - 1] : "";
    let dt = logNormal(rand, profile.charMedian, profile.sigma);

    if (prev === " ") {
      dt += Math.round(profile.wordPause * (0.7 + 0.6 * rand()));
    } else if (prev === "," || prev === ";" || prev === ":") {
      dt += Math.round(profile.clausePause * (0.8 + 0.4 * rand()));
    } else if (profile.thinkProb && prev === " " && rand() < profile.thinkProb) {
      dt += profile.thinkPause;
    }

    if (i === 0) dt = 0;
    t += dt;
    cur += ch;
    events.push({ t, text: cur, inputType: "insertText" });
  }
  return events;
}

const PROFILES = [
  { name: "fast_95wpm",  charMedian: 95,  sigma: 0.22, wordPause: 45,  clausePause: 180 },
  { name: "med_55wpm",   charMedian: 175, sigma: 0.25, wordPause: 110, clausePause: 280 },
  { name: "slow_28wpm",  charMedian: 330, sigma: 0.28, wordPause: 210, clausePause: 420 },
  { name: "burst_think", charMedian: 105, sigma: 0.22, wordPause: 55,  clausePause: 620 },
  { name: "paste_edit",  kind: "paste_then_edit" },
];

const SENTENCES = [
  {
    id: "en_ko_punct",
    target: "Korean",
    text: "Could we move the review to Thursday, since the team needs a day?",
  },
  {
    id: "en_es_plain",
    target: "Spanish",
    text: "Let me know once the package arrives and I will stop by",
  },
];

// ── Debouncing strategies ───────────────────────────────────────────────────

function classifyBoundary(text, inputType) {
  if (inputType === "insertFromPaste") return "paste";
  if (/[.!?。！？\n]\s*$/.test(text)) return "sentence";
  if (/[,;:\-—]\s*$/.test(text)) return "clause";
  if (/\s$/.test(text)) return "word";
  return "midword";
}

function makeStrategy(name) {
  // Adaptive cadence tracker state (shared shape for adaptive strategies)
  let lastEventAt = null;
  let ewma = 180;
  let ewmaDev = 45;
  let samples = 0;

  function updateCadence(now, inputType) {
    if (inputType === "insertFromPaste") {
      lastEventAt = now;
      return;
    }
    if (lastEventAt !== null) {
      const dt = now - lastEventAt;
      // Ignore long idle gaps (>1500ms) so thinking pauses don't poison typing speed estimate.
      if (dt >= 25 && dt <= 1500) {
        const alpha = samples < 4 ? 0.45 : 0.25;
        if (samples === 0) {
          ewma = dt;
          ewmaDev = dt * 0.25;
        } else {
          const err = Math.abs(dt - ewma);
          ewma = (1 - alpha) * ewma + alpha * dt;
          ewmaDev = (1 - alpha) * ewmaDev + alpha * err;
        }
        samples++;
      }
    }
    lastEventAt = now;
  }

  return {
    name,
    // Returns { delayMs, abortInFlight }
    onInput(now, text, inputType, { inFlight }) {
      updateCadence(now, inputType);
      const boundary = classifyBoundary(text, inputType);
      const trimmed = text.trim();
      if (trimmed.length < 2) return { delayMs: null, abortInFlight: false };

      if (name === "fixed-150") {
        return { delayMs: 150, abortInFlight: true };
      }
      if (name === "fixed-400") {
        return { delayMs: 400, abortInFlight: true };
      }
      if (name === "ewma-simple") {
        // Classic speed-adaptive: ~1.8x user's EWMA IKI, clamped to [140, 550]ms.
        const d = Math.round(Math.max(140, Math.min(550, ewma * 1.8 + ewmaDev * 0.8)));
        return { delayMs: d, abortInFlight: true };
      }
      if (name === "boundary-adaptive") {
        // Adapts both to typing cadence AND syntactic boundary.
        if (boundary === "paste") return { delayMs: 0, abortInFlight: true };
        const p90 = ewma + 1.4 * ewmaDev;
        let d;
        if (boundary === "sentence") {
          d = Math.max(70, Math.min(140, Math.round(ewma * 0.75)));
        } else if (boundary === "clause") {
          d = Math.max(110, Math.min(240, Math.round(ewma * 1.1 + ewmaDev * 0.5)));
        } else if (boundary === "word") {
          d = Math.max(140, Math.min(340, Math.round(p90 * 1.15)));
        } else {
          // Mid-word: wait noticeably longer than the user's normal keystroke rhythm
          // so we don't fire on half-typed words, yet fire promptly once they stop!
          d = Math.max(190, Math.min(560, Math.round(p90 * 1.65)));
        }
        return { delayMs: d, abortInFlight: true };
      }
      if (name === "speculative-warm") {
        // Like boundary-adaptive, EXCEPT:
        // 1) At sentence/paste, fire almost immediately (and abort stale in-flight).
        // 2) At word/clause boundaries, fire eagerly ONLY if the server is idle
        //    (warming KV prefix cache + showing live preview without thrashing abort!).
        // 3) Mid-word: wait p90*1.55 (tight stop detection) and abort only once timer fires.
        if (boundary === "paste") return { delayMs: 0, abortInFlight: true };
        const p90 = ewma + 1.3 * ewmaDev;
        if (boundary === "sentence") {
          return { delayMs: Math.max(50, Math.min(110, Math.round(ewma * 0.6))), abortInFlight: true };
        }
        if (boundary === "clause" || boundary === "word") {
          if (!inFlight) {
            // Free speculative preview + KV prefix warmup!
            const mult = boundary === "clause" ? 0.9 : 1.05;
            const d = Math.max(95, Math.min(260, Math.round(ewma * mult + ewmaDev * 0.4)));
            return { delayMs: d, abortInFlight: false };
          }
          // Server is busy finishing a short preview: don't thrash-cancel it mid-word;
          // wait slightly longer so it either finishes or we coalesce cleanly.
          return { delayMs: Math.max(220, Math.min(480, Math.round(p90 * 1.5))), abortInFlight: true };
        }
        // Mid-word
        const d = Math.max(175, Math.min(480, Math.round(p90 * 1.55)));
        return { delayMs: d, abortInFlight: true };
      }
      throw new Error(`unknown strategy: ${name}`);
    },
  };
}

// ── Live llama-server streaming call ────────────────────────────────────────

async function streamTranslate(text, target, signal) {
  const t0 = performance.now();
  const res = await fetch(`${BASE_URL}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", "authorization": "Bearer local" },
    body: JSON.stringify({
      model: MODEL,
      messages: [
        { role: "system", content: SYS_PROMPT },
        { role: "user", content: `Translate to ${target}:\n${text}` },
      ],
      max_tokens: 256,
      stream: true,
      timings_per_token: true,
    }),
    signal,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let firstTokAt = null;
  let out = "";
  let timings = null;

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
        const c = chunk.choices?.[0]?.delta?.content;
        if (c) {
          if (firstTokAt === null) firstTokAt = performance.now();
          out += c;
        }
        if (chunk.timings) timings = chunk.timings;
      } catch { /* ignore */ }
    }
  }

  return {
    out,
    ttftMs: firstTokAt !== null ? firstTokAt - t0 : null,
    totalMs: performance.now() - t0,
    timings,
  };
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

// Clear KV prefix cache between runs by sending a tiny dummy request with a unique system nonce
// so strategies are compared fairly on cold-to-warm behavior!
async function resetServerCache(nonce) {
  const ctrl = new AbortController();
  await fetch(`${BASE_URL}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: MODEL,
      messages: [{ role: "user", content: `reset-${nonce}` }],
      max_tokens: 1,
      stream: false,
    }),
    signal: ctrl.signal,
  }).then((r) => r.text());
}

async function runSimulation(strategyName, profile, sentence, seed) {
  const trace = buildTypingTrace(sentence.text, profile, seed);
  const strategy = makeStrategy(strategyName);

  await resetServerCache(`${strategyName}-${profile.name}-${sentence.id}-${seed}`);

  let timer = null;
  let activeCtrl = null;
  let activeText = null;
  let latestTypedText = "";
  let reqCount = 0;
  let abortCount = 0;
  let gpuMs = 0;
  let firstPreviewAt = null;
  let finalResult = null;
  let finalFireAt = null;

  const simStart = performance.now();
  const lastEventOffset = trace[trace.length - 1].t;
  let finalKeystrokeAt = null;

  const pendingPromises = new Set();

  function fireRequest(textToTranslate, abortExisting) {
    if (textToTranslate === activeText && activeCtrl) return;
    if (abortExisting && activeCtrl) {
      activeCtrl.abort();
      abortCount++;
      activeCtrl = null;
    }

    const ctrl = new AbortController();
    activeCtrl = ctrl;
    activeText = textToTranslate;
    reqCount++;
    const firedAt = performance.now();
    const isFinalText = textToTranslate === sentence.text;
    if (isFinalText) finalFireAt = firedAt;

    const p = streamTranslate(textToTranslate, sentence.target, ctrl.signal)
      .then((res) => {
        if (activeCtrl === ctrl) activeCtrl = null;
        if (res.out && firstPreviewAt === null) firstPreviewAt = performance.now();
        if (res.timings) {
          gpuMs += (res.timings.prompt_ms || 0) + (res.timings.predicted_ms || 0);
        } else {
          gpuMs += res.totalMs;
        }
        if (isFinalText) {
          finalResult = {
            ...res,
            firedAt,
            doneAt: performance.now(),
            firstTokAt: firedAt + (res.ttftMs ?? res.totalMs),
          };
        }
      })
      .catch((e) => {
        if (activeCtrl === ctrl) activeCtrl = null;
        if (e.name !== "AbortError") throw e;
      })
      .finally(() => {
        pendingPromises.delete(p);
      });

    pendingPromises.add(p);
  }

  // Replay keystrokes in real wall-clock time!
  for (let i = 0; i < trace.length; i++) {
    const ev = trace[i];
    const targetWall = simStart + ev.t;
    const wait = targetWall - performance.now();
    if (wait > 0) await sleep(wait);

    const now = performance.now();
    latestTypedText = ev.text;
    if (i === trace.length - 1) finalKeystrokeAt = now;

    if (timer) {
      clearTimeout(timer);
      timer = null;
    }

    const decision = strategy.onInput(now, ev.text, ev.inputType, {
      inFlight: Boolean(activeCtrl),
    });
    if (decision.delayMs !== null) {
      const capturedText = ev.text;
      timer = setTimeout(() => {
        timer = null;
        fireRequest(capturedText, decision.abortInFlight);
      }, decision.delayMs);
    }
  }

  // Wait for final timer & final request to finish.
  const deadline = performance.now() + 15000;
  while ((!finalResult || timer || pendingPromises.size > 0) && performance.now() < deadline) {
    await sleep(15);
  }

  const typingDurationMs = Math.max(lastEventOffset, 1);
  const waitTtftMs = finalResult ? Math.round(finalResult.firstTokAt - finalKeystrokeAt) : -1;
  const waitDoneMs = finalResult ? Math.round(finalResult.doneAt - finalKeystrokeAt) : -1;
  const fireDelayMs = finalFireAt ? Math.round(finalFireAt - finalKeystrokeAt) : -1;
  const cacheN = finalResult?.timings?.cache_n ?? 0;
  const promptN = finalResult?.timings?.prompt_n ?? 0;
  const totalPrompt = cacheN + promptN;
  const cachePct = totalPrompt > 0 ? Math.round((100 * cacheN) / totalPrompt) : 0;
  const previewReadyBeforeStop = firstPreviewAt !== null && firstPreviewAt < finalKeystrokeAt;

  return {
    strategy: strategyName,
    profile: profile.name,
    sentence: sentence.id,
    fireDelayMs,
    waitTtftMs,
    waitDoneMs,
    reqs: reqCount,
    aborts: abortCount,
    cachePct,
    gpuMs: Math.round(gpuMs),
    previewBeforeStop: previewReadyBeforeStop ? 1 : 0,
  };
}

const STRATEGIES = [
  "fixed-150",
  "fixed-400",
  "ewma-simple",
  "boundary-adaptive",
  "speculative-warm",
];

console.log(`Benchmarking ${STRATEGIES.length} debounce strategies x ${PROFILES.length} typing profiles x ${SENTENCES.length} prompts against ${BASE_URL}\n`);

const rows = [];
for (const sentence of SENTENCES) {
  for (const profile of PROFILES) {
    // Interleave strategies per (sentence, profile) to neutralize thermal drift.
    for (const strat of STRATEGIES) {
      const r = await runSimulation(strat, profile, sentence, 1337 + PROFILES.indexOf(profile));
      rows.push(r);
      process.stdout.write(
        `${strat.padEnd(18)} ${profile.name.padEnd(12)} ${sentence.id.padEnd(9)} ` +
        `fire=${String(r.fireDelayMs).padStart(4)}ms  ttft=${String(r.waitTtftMs).padStart(4)}ms  ` +
        `done=${String(r.waitDoneMs).padStart(4)}ms  reqs=${String(r.reqs).padStart(2)}  ` +
        `aborts=${String(r.aborts).padStart(2)}  cache=${String(r.cachePct).padStart(3)}%  ` +
        `gpu=${String(r.gpuMs).padStart(5)}ms  prev=${r.previewBeforeStop}\n`,
      );
    }
    console.log("");
  }
}

console.log("=== SUMMARY BY STRATEGY (mean across all 5 typing speeds x 2 languages) ===");
console.log(
  "strategy".padEnd(19) +
  "fire_ms".padStart(9) +
  "wait_ttft".padStart(11) +
  "wait_done".padStart(11) +
  "reqs".padStart(7) +
  "aborts".padStart(8) +
  "cache%".padStart(8) +
  "gpu_ms".padStart(9) +
  "preview%".padStart(10),
);
for (const strat of STRATEGIES) {
  const s = rows.filter((r) => r.strategy === strat);
  const avg = (fn) => s.reduce((a, b) => a + fn(b), 0) / s.length;
  console.log(
    strat.padEnd(19) +
    `${avg((r) => r.fireDelayMs).toFixed(0)}ms`.padStart(9) +
    `${avg((r) => r.waitTtftMs).toFixed(0)}ms`.padStart(11) +
    `${avg((r) => r.waitDoneMs).toFixed(0)}ms`.padStart(11) +
    `${avg((r) => r.reqs).toFixed(1)}`.padStart(7) +
    `${avg((r) => r.aborts).toFixed(1)}`.padStart(8) +
    `${avg((r) => r.cachePct).toFixed(0)}%`.padStart(8) +
    `${avg((r) => r.gpuMs).toFixed(0)}ms`.padStart(9) +
    `${(100 * avg((r) => r.previewBeforeStop)).toFixed(0)}%`.padStart(10),
  );
}
