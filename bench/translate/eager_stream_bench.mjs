/**
 * Head-to-head live benchmark on :8080 (V3-KO) comparing:
 *   1. trailing-adaptive (current adaptiveDebounce.js: resets timer on every key)
 *   2. eager-stream      (fires eagerly at word boundaries whenever server is idle,
 *                         lets in-flight streams finish & immediately coalesces catch-up,
 *                         only aborts stale in-flight when user pauses or jumps far ahead)
 *
 * Measures:
 *   - first_live_pct : how far through typing (% of chars) the FIRST live translation appears
 *   - live_updates   : completed live translations shown WHILE typing
 *   - wait_ttft_ms   : ms after FINAL keypress until first token of final translation
 *   - wait_done_ms   : ms after FINAL keypress until COMPLETE final translation
 *   - aborts / reqs  : churn efficiency
 */

const BASE_URL = process.env.TRANSLATE_URL || "http://127.0.0.1:8080/v1";
const MODEL = process.env.TRANSLATE_MODEL || "qwen4-35b-a3b-uncensored";
const SYS_PROMPT =
  "You are a professional translator. Translate the user's text into the requested " +
  "target language accurately and naturally, preserving tone, idioms, and register. " +
  "Output ONLY the translation—no explanations, notes, or surrounding quotes.";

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

function buildTrace(text, profile, seed) {
  const rand = mulberry32(seed);
  const events = [];
  let t = 0;
  let cur = "";
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const prev = i > 0 ? text[i - 1] : "";
    let dt = i === 0 ? 0 : logNormal(rand, profile.charMedian, profile.sigma);
    if (prev === " ") dt += Math.round(profile.wordPause * (0.7 + 0.6 * rand()));
    else if (prev === ",") dt += Math.round(profile.clausePause * (0.8 + 0.4 * rand()));
    t += dt;
    cur += ch;
    events.push({ t, text: cur });
  }
  return events;
}

const PROFILES = [
  { name: "fast_95wpm", charMedian: 95,  sigma: 0.22, wordPause: 45,  clausePause: 180 },
  { name: "med_55wpm",  charMedian: 175, sigma: 0.25, wordPause: 110, clausePause: 280 },
  { name: "slow_28wpm", charMedian: 330, sigma: 0.28, wordPause: 210, clausePause: 420 },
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

function classifyBoundary(text) {
  if (/[.!?。！？\n]\s*$/.test(text)) return "sentence";
  if (/[,;:\-—]\s*$/.test(text)) return "clause";
  if (/\s$/.test(text)) return "word";
  return "midword";
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, Math.round(v)));
}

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
      } catch { /* ignore */ }
    }
  }
  return { out, ttftMs: firstTokAt !== null ? firstTokAt - t0 : null, totalMs: performance.now() - t0 };
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function runOne(mode, profile, sentence, seed) {
  const trace = buildTrace(sentence.text, profile, seed);
  let lastEventAt = null;
  let ewma = 175;
  let dev = 45;
  let samples = 0;

  let timer = null;
  let activeCtrl = null;
  let activeText = "";
  let latestText = "";
  let lastCompletedText = "";

  let reqs = 0;
  let aborts = 0;
  let liveCompletedBeforeStop = 0;
  let firstOutputAt = null;
  let finalResult = null;
  let finalKeyAt = null;
  const pending = new Set();

  function updateCadence(now) {
    if (lastEventAt !== null) {
      const dt = now - lastEventAt;
      if (dt >= 25 && dt <= 1500) {
        const alpha = samples < 4 ? 0.45 : 0.25;
        if (samples === 0) { ewma = dt; dev = dt * 0.25; }
        else { dev = (1 - alpha) * dev + alpha * Math.abs(dt - ewma); ewma = (1 - alpha) * ewma + alpha * dt; }
        samples++;
      }
    }
    lastEventAt = now;
  }

  function trailingDelay(text) {
    const b = classifyBoundary(text);
    const p90 = ewma + 1.3 * dev;
    if (b === "sentence") return clamp(ewma * 0.65, 55, 120);
    if (b === "clause") return clamp(ewma * 1.0 + dev * 0.4, 90, 220);
    if (b === "word") return clamp(p90 * 1.05, 110, 280);
    return clamp(p90 * 1.45, 175, 420);
  }

  function launch(textToTranslate, { abortExisting }) {
    const trimmed = textToTranslate.trim();
    if (!trimmed) return;
    if (trimmed === lastCompletedText) return;
    if (activeCtrl && trimmed === activeText) return;

    if (activeCtrl) {
      if (!abortExisting) return;
      activeCtrl.abort();
      aborts++;
      activeCtrl = null;
    }

    const ctrl = new AbortController();
    activeCtrl = ctrl;
    activeText = trimmed;
    reqs++;
    const firedAt = performance.now();
    const isFinal = trimmed === sentence.text.trim();

    const p = streamTranslate(trimmed, sentence.target, ctrl.signal)
      .then((res) => {
        if (activeCtrl === ctrl) activeCtrl = null;
        lastCompletedText = trimmed;
        const doneAt = performance.now();
        if (res.out && firstOutputAt === null) firstOutputAt = firedAt + (res.ttftMs ?? res.totalMs);
        if (finalKeyAt === null || doneAt < finalKeyAt) {
          liveCompletedBeforeStop++;
        }
        if (isFinal) {
          finalResult = {
            ...res,
            firedAt,
            firstTokAt: firedAt + (res.ttftMs ?? res.totalMs),
            doneAt,
          };
        } else if (mode === "eager-stream") {
          // Catch-up: if user typed more while we were streaming, fire immediately on word/punct
          // or let the tight trailing timer fire if they are mid-word!
          const cur = latestText.trim();
          if (cur && cur !== trimmed) {
            const b = classifyBoundary(latestText);
            if (b !== "midword" || cur.length - trimmed.length >= 8) {
              if (timer) { clearTimeout(timer); timer = null; }
              launch(latestText, { abortExisting: false });
            }
          }
        }
      })
      .catch((e) => {
        if (activeCtrl === ctrl) activeCtrl = null;
        if (e.name !== "AbortError") throw e;
      })
      .finally(() => pending.delete(p));
    pending.add(p);
  }

  const simStart = performance.now();
  const totalTypingMs = Math.max(trace[trace.length - 1].t, 1);

  for (let i = 0; i < trace.length; i++) {
    const ev = trace[i];
    const wait = simStart + ev.t - performance.now();
    if (wait > 0) await sleep(wait);

    const now = performance.now();
    updateCadence(now);
    latestText = ev.text;
    if (i === trace.length - 1) finalKeyAt = now;

    if (timer) { clearTimeout(timer); timer = null; }

    if (mode === "trailing-adaptive") {
      const d = trailingDelay(ev.text);
      const cap = ev.text;
      timer = setTimeout(() => { timer = null; launch(cap, { abortExisting: true }); }, d);
    } else {
      // eager-stream:
      // 1) If server is IDLE and we hit a word/clause/sentence boundary with new content,
      //    fire IMMEDIATELY (0ms) so translation streams LIVE while typing!
      // 2) Always set a tight trailing stop-detector timer (faster than trailing-adaptive)
      //    so the final word fires promptly when the user stops, aborting stale in-flight
      //    only if the in-flight text is outdated.
      const b = classifyBoundary(ev.text);
      const trimmed = ev.text.trim();
      if (!activeCtrl && trimmed.length >= 2 && (b === "word" || b === "clause" || b === "sentence")) {
        launch(ev.text, { abortExisting: false });
      }
      // Tight trailing timer to catch the final word (or abort stale preview once user stops)
      const p90 = ewma + 1.15 * dev;
      const stopDelay = b === "sentence"
        ? clamp(ewma * 0.45, 35, 85)
        : b === "word"
          ? clamp(p90 * 0.85, 80, 220)
          : clamp(p90 * 1.25, 140, 340);
      const cap = ev.text;
      timer = setTimeout(() => {
        timer = null;
        if (cap.trim() !== lastCompletedText) {
          launch(cap, { abortExisting: true });
        }
      }, stopDelay);
    }
  }

  const deadline = performance.now() + 12000;
  while ((!finalResult || timer || pending.size > 0) && performance.now() < deadline) {
    await sleep(15);
  }

  const firstPct = firstOutputAt !== null
    ? Math.min(100, Math.round((100 * (firstOutputAt - simStart)) / totalTypingMs))
    : 100;

  return {
    mode,
    profile: profile.name,
    sentence: sentence.id,
    firstPct,
    liveUpdates: liveCompletedBeforeStop,
    waitTtft: finalResult ? Math.round(finalResult.firstTokAt - finalKeyAt) : -1,
    waitDone: finalResult ? Math.round(finalResult.doneAt - finalKeyAt) : -1,
    reqs,
    aborts,
  };
}

// Warm system prompt cache once
await streamTranslate("Hello", "Korean", new AbortController().signal);

const rows = [];
for (const sentence of SENTENCES) {
  for (const profile of PROFILES) {
    for (const mode of ["trailing-adaptive", "eager-stream"]) {
      const r = await runOne(mode, profile, sentence, 2026 + PROFILES.indexOf(profile));
      rows.push(r);
      console.log(
        `${r.mode.padEnd(18)} ${r.profile.padEnd(11)} ${r.sentence.padEnd(12)} ` +
        `first_out=${String(r.firstPct).padStart(3)}%  live_done=${String(r.liveUpdates).padStart(2)}  ` +
        `wait_ttft=${String(r.waitTtft).padStart(4)}ms  wait_done=${String(r.waitDone).padStart(4)}ms  ` +
        `reqs=${String(r.reqs).padStart(2)}  aborts=${r.aborts}`,
      );
    }
  }
  console.log("");
}

console.log("=== MEAN SUMMARY ===");
for (const mode of ["trailing-adaptive", "eager-stream"]) {
  const s = rows.filter((r) => r.mode === mode);
  const avg = (fn) => s.reduce((a, b) => a + fn(b), 0) / s.length;
  console.log(
    `${mode.padEnd(18)} first_out=${avg((r) => r.firstPct).toFixed(0).padStart(3)}%  ` +
    `live_done=${avg((r) => r.liveUpdates).toFixed(1).padStart(4)}  ` +
    `wait_ttft=${avg((r) => r.waitTtft).toFixed(0).padStart(4)}ms  ` +
    `wait_done=${avg((r) => r.waitDone).toFixed(0).padStart(4)}ms  ` +
    `reqs=${avg((r) => r.reqs).toFixed(1).padStart(4)}  aborts=${avg((r) => r.aborts).toFixed(1)}`,
  );
}
