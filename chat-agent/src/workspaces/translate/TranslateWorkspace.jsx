import { useState, useEffect, useRef } from "preact/hooks";
import { streamSSE } from "../../lib/api.js";
import { DeploymentBar } from "../../components/DeploymentBar.jsx";
import { ErrorBanner } from "../../components/ErrorBanner.jsx";
import { MetricsLine } from "../../components/MetricsLine.jsx";
import { buildTranslationRequest } from "./promptBuilders.js";
import { createAdaptiveDebouncer, computeSmoothDisplay } from "./adaptiveDebounce.js";

const FALLBACK_LANGUAGES = [
  { code: "en", label: "English", short: "EN" },
  { code: "ko", label: "Korean", short: "KO" },
  { code: "es", label: "Spanish", short: "ES" },
];

export function TranslateWorkspace({
  deployment,
  deployments,
  guiError,
  onSelectDeployment,
  onSwitchWorkspace,
}) {
  const uiConfig = deployment?.uiConfig || {};
  const languages = uiConfig.languages?.length ? uiConfig.languages : FALLBACK_LANGUAGES;
  const allowCustom = uiConfig.allowCustomLanguage !== false;
  const promptStyle = uiConfig.promptStyle || "instruct";

  const [liveMode, setLiveMode] = useState(true);
  const [sourceCode, setSourceCode] = useState("auto");
  const [targetCode, setTargetCode] = useState(languages[0]?.code || "en");
  const [customTarget, setCustomTarget] = useState("");
  const [useCustomTarget, setUseCustomTarget] = useState(false);

  const [sourceText, setSourceText] = useState("");
  // Double-buffered output for flicker-free LCP smooth streaming:
  const [committedOutput, setCommittedOutput] = useState("");
  const [incomingOutput, setIncomingOutput] = useState("");
  const [timings, setTimings] = useState(null);
  const [liveStats, setLiveStats] = useState(null);
  const [finishReason, setFinishReason] = useState(null);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [history, setHistory] = useState([]);
  const [cadenceInfo, setCadenceInfo] = useState(null);

  const debouncerRef = useRef(null);
  if (!debouncerRef.current) debouncerRef.current = createAdaptiveDebouncer();

  const timerRef = useRef(null);
  const abortRef = useRef(null);
  const reqIdRef = useRef(0);
  const composingRef = useRef(false);
  const cursorPosRef = useRef(null);
  const inFlightTextRef = useRef("");
  const inFlightHasTokRef = useRef(false);
  const forceCatchUpRef = useRef(false);
  const lastCompletedTextRef = useRef("");
  const lastCompletedKeyRef = useRef("");
  // Mirror latest UI values in a ref so 0ms stream-completion catch-up always sees fresh state.
  const latestRef = useRef({
    sourceText: "",
    sourceCode: "auto",
    targetCode: languages[0]?.code || "en",
    customTarget: "",
    useCustomTarget: false,
    liveMode: true,
  });
  latestRef.current = {
    sourceText,
    sourceCode,
    targetCode,
    customTarget,
    useCustomTarget,
    liveMode,
  };

  function clearTimer() {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }

  function resolveSourceLabel(code = sourceCode) {
    if (code === "auto") return "Auto";
    return languages.find((l) => l.code === code)?.label || code;
  }

  function resolveTargetLabel(
    code = targetCode,
    custom = customTarget,
    isCustom = useCustomTarget,
  ) {
    if (isCustom && custom.trim()) return custom.trim();
    return languages.find((l) => l.code === code)?.label || code;
  }

  useEffect(() => {
    if (sourceCode !== "auto" && !languages.some((l) => l.code === sourceCode)) {
      setSourceCode("auto");
    }
    if (!useCustomTarget && !languages.some((l) => l.code === targetCode)) {
      setTargetCode(languages[0]?.code || "en");
    }
  }, [deployment?.url, languages]);

  useEffect(
    () => () => {
      clearTimer();
      abortRef.current?.abort();
    },
    [],
  );

  async function runTranslation(
    textRaw,
    {
      srcCode = latestRef.current.sourceCode,
      dstCode = latestRef.current.targetCode,
      customDst = latestRef.current.customTarget,
      isCustomDst = latestRef.current.useCustomTarget,
      force = false,
      abortExisting = true,
      clearPrevious = false,
    } = {},
  ) {
    if (!deployment) {
      setError("No local LLM deployment is running. Start one with `make translate`.");
      return;
    }

    const text = textRaw.trim();
    if (!text) {
      abortRef.current?.abort();
      inFlightTextRef.current = "";
      lastCompletedTextRef.current = "";
      setCommittedOutput("");
      setIncomingOutput("");
      setTimings(null);
      lastCompletedKeyRef.current = "";
      return;
    }

    const sourceLabel = resolveSourceLabel(srcCode);
    const targetLabel = resolveTargetLabel(dstCode, customDst, isCustomDst);
    const reqKey = `${deployment.url}|${sourceLabel}|${targetLabel}|${promptStyle}|${text}`;
    if (!force && reqKey === lastCompletedKeyRef.current) return;

    if (abortRef.current) {
      if (!force && inFlightTextRef.current === text) return;
      if (!abortExisting) return;
      abortRef.current.abort();
      abortRef.current = null;
    }

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    inFlightTextRef.current = text;
    inFlightHasTokRef.current = false;
    forceCatchUpRef.current = false;
    const myReqId = ++reqIdRef.current;

    const { system, messages } = buildTranslationRequest(promptStyle, {
      text,
      sourceLabel,
      targetLabel,
      systemOverride: uiConfig.system_prompt || "",
    });

    setError("");
    setFinishReason(null);
    setStreaming(true);
    if (clearPrevious) setCommittedOutput("");
    setIncomingOutput("");

    const reqStart = performance.now();
    let firstTokAt = 0;
    let tokCount = 0;
    let fullText = "";
    let liveTimings = null;
    let finalMeta = null;
    let streamErr = null;
    let aborted = false;

    const paintStats = () => {
      if (reqIdRef.current !== myReqId) return;
      const now = performance.now();
      const waitSec = (now - reqStart) / 1000;
      const genSec = firstTokAt ? Math.max((now - firstTokAt) / 1000, 0.001) : 0.001;
      setLiveStats({ firstTokAt, tokCount, waitSec, approxTps: tokCount / genSec });
      if (liveTimings) setTimings(liveTimings);
    };

    paintStats();
    const ticker = setInterval(paintStats, 120);

    try {
      await streamSSE(
        "/api/chat/stream",
        {
          system,
          messages,
          opts: {
            upstream: deployment.url,
            model: deployment.modelId,
            cancelKey: "translate",
          },
        },
        {
          signal: ctrl.signal,
          onDelta: ({ content, timings: t }) => {
            if (reqIdRef.current !== myReqId) return;
            if (t) liveTimings = t;
            if (content) {
              if (!firstTokAt) {
                firstTokAt = performance.now();
                inFlightHasTokRef.current = true;
              }
              tokCount += 1;
              fullText += content;
              setIncomingOutput(fullText);
              paintStats();
            }
          },
          onMeta: (meta) => {
            finalMeta = meta;
          },
          onError: (msg) => {
            streamErr = msg;
            if (reqIdRef.current === myReqId) setError(msg);
          },
        },
      );
    } catch (e) {
      if (e.name === "AbortError") {
        aborted = true;
      } else {
        streamErr = e.message || String(e);
        if (reqIdRef.current === myReqId) setError(streamErr);
      }
    } finally {
      clearInterval(ticker);
      if (reqIdRef.current === myReqId) {
        abortRef.current = null;
        inFlightTextRef.current = "";
        inFlightHasTokRef.current = false;
        setStreaming(false);
        setLiveStats(null);
      }
    }

    if (reqIdRef.current !== myReqId || aborted) return;

    const elapsed = Math.round(performance.now() - reqStart);
    const t = finalMeta?.timings || liveTimings;
    const finalTimings = t
      ? { ...t, elapsed_ms: finalMeta?.elapsed_ms ?? elapsed, ttft_ms: finalMeta?.ttft_ms }
      : { elapsed_ms: elapsed, ttft_ms: finalMeta?.ttft_ms };

    setTimings(finalTimings);
    setFinishReason(finalMeta?.finish_reason || null);

    if (fullText && !streamErr) {
      setCommittedOutput(fullText);
      setIncomingOutput("");
      lastCompletedTextRef.current = text;
      lastCompletedKeyRef.current = reqKey;

      const nowMs = Date.now();
      setHistory((prev) => {
        const entry = {
          id: nowMs,
          sourceLabel,
          targetLabel,
          sourceText: text,
          outputText: fullText,
          timings: finalTimings,
        };
        const head = prev[0];
        if (
          head &&
          nowMs - head.id < 20000 &&
          head.targetLabel === targetLabel &&
          (text.startsWith(head.sourceText) || head.sourceText.startsWith(text))
        ) {
          return [entry, ...prev.slice(1)];
        }
        return [entry, ...prev.slice(0, 14)];
      });

      // Zero-latency catch-up: if the user typed more while this pass was streaming,
      // immediately kick off the next pass when either (a) stop timer already expired
      // (forceCatchUpRef) or (b) they hit a boundary / grew significantly.
      const cur = latestRef.current;
      const mustCatchUp = forceCatchUpRef.current;
      forceCatchUpRef.current = false;
      if (
        cur.liveMode &&
        !composingRef.current &&
        cur.sourceText.trim() &&
        cur.sourceText.trim() !== text &&
        (mustCatchUp ||
          debouncerRef.current.shouldCatchUpImmediately(cur.sourceText, text, {
            cursorPos: cursorPosRef.current,
          }))
      ) {
        clearTimer();
        runTranslation(cur.sourceText, { abortExisting: false });
      }
    }
  }

  function scheduleLiveTranslation(nextText, inputType = "insertText", cursorPos = null) {
    clearTimer();
    cursorPosRef.current = cursorPos;
    if (!liveMode || !deployment) return;

    if (!nextText.trim()) {
      abortRef.current?.abort();
      inFlightTextRef.current = "";
      lastCompletedTextRef.current = "";
      setCommittedOutput("");
      setIncomingOutput("");
      setTimings(null);
      setCadenceInfo(null);
      lastCompletedKeyRef.current = "";
      return;
    }

    const plan = debouncerRef.current.planInput(nextText, {
      inputType,
      cursorPos,
      composing: composingRef.current,
      inFlight: Boolean(abortRef.current),
      lastDispatchedText: inFlightTextRef.current || lastCompletedTextRef.current,
    });
    if (!plan) return;

    setCadenceInfo(plan);

    // If user deleted a chunk of text that's currently streaming, cancel that obsolete
    // stream immediately instead of wasting GPU finishing deleted words.
    if (plan.cancelStaleNow && abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      inFlightTextRef.current = "";
      inFlightHasTokRef.current = false;
    }

    // 1. Eager stream-ahead: start translating immediately while typing when server is idle!
    if (plan.eagerNow) {
      runTranslation(nextText, { abortExisting: plan.abortInFlight });
      if (plan.stopDelayMs === 0) return;
    }

    // 2. Adaptive stop detector: guarantees the final text is ALWAYS translated.
    //    If an older pass is still prefilling or clearly stale, abort it immediately;
    //    if it's mid-decode and nearly identical, mark forceCatchUp so it lands + immediately catches up.
    timerRef.current = setTimeout(() => {
      timerRef.current = null;
      const cur = latestRef.current.sourceText;
      if (!cur.trim()) return;
      const shouldAbortNow = plan.abortInFlight || !inFlightHasTokRef.current;
      if (abortRef.current && !shouldAbortNow) {
        forceCatchUpRef.current = true;
        return;
      }
      runTranslation(cur, { abortExisting: true });
    }, plan.stopDelayMs);
  }

  function triggerImmediate(overrides = {}, delayMs = 0) {
    clearTimer();
    const text = overrides.text !== undefined ? overrides.text : sourceText;
    if (!liveMode || !deployment || !text.trim()) return;
    const opts = { ...overrides, abortExisting: true, clearPrevious: true };
    if (delayMs === 0) {
      runTranslation(text, opts);
    } else {
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        runTranslation(text, opts);
      }, delayMs);
    }
  }

  function handleSwap() {
    if (useCustomTarget || sourceCode === "auto") return;
    clearTimer();
    abortRef.current?.abort();
    const nextSrc = targetCode;
    const nextDst = sourceCode;
    const currentOut = (streaming && incomingOutput) ? incomingOutput : committedOutput;
    setSourceCode(nextSrc);
    setTargetCode(nextDst);
    if (currentOut.trim()) {
      setSourceText(currentOut);
      lastCompletedKeyRef.current = "";
      triggerImmediate({ text: currentOut, srcCode: nextSrc, dstCode: nextDst });
    }
  }

  const display = computeSmoothDisplay(committedOutput, incomingOutput, streaming);
  const copyableText = (streaming && incomingOutput) ? incomingOutput : committedOutput;

  async function handleCopyOutput() {
    if (!copyableText) return;
    try {
      await navigator.clipboard.writeText(copyableText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch { /* clipboard denied */ }
  }

  const statusClass = guiError || !deployment ? "err" : "ok";
  const statusText = guiError
    ? "gui server offline"
    : deployment
      ? `${deployment.portLabel} · ${deployment.profileLabel || deployment.profile || "ready"}`
      : "offline";

  return (
    <div class="tr-shell">
      <header class="chat-header">
        <div class="chat-header-left">
          <h1 class="tr-title">Translate</h1>
          <span class="tr-status">
            <span class={`status-dot ${statusClass}`} />
            <span class="status-label">{statusText}</span>
          </span>
        </div>

        <div class="chat-header-right">
          <button
            type="button"
            class={`hdr-btn${liveMode ? " has-value" : ""}`}
            title="Stream translations eagerly as you type (adapts to your typing speed)"
            onClick={() => {
              clearTimer();
              setLiveMode((v) => !v);
            }}
          >
            Live
          </button>
          <button
            type="button"
            class="hdr-btn"
            title="Switch to standard multi-turn chat view"
            onClick={() => onSwitchWorkspace("chat")}
          >
            Chat view
          </button>
        </div>
      </header>

      <div class="tr-body">
        <div class="tr-container">
          <div class="tr-controls">
            <div class="tr-lang-group">
              <span class="tr-label">From</span>
              <select
                class="tr-select"
                aria-label="Source language"
                value={sourceCode}
                onChange={(e) => {
                  const next = e.currentTarget.value;
                  setSourceCode(next);
                  triggerImmediate({ srcCode: next });
                }}
              >
                <option value="auto">Auto</option>
                {languages.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.label}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              class="tr-swap-btn"
              title="Swap languages"
              disabled={sourceCode === "auto" || useCustomTarget}
              onClick={handleSwap}
            >
              ⇄
            </button>

            <div class="tr-lang-group">
              <span class="tr-label">To</span>
              <div class="tr-pills">
                {languages.map((lang) => (
                  <button
                    key={lang.code}
                    type="button"
                    class={`tr-pill${!useCustomTarget && targetCode === lang.code ? " active" : ""}`}
                    onClick={() => {
                      setUseCustomTarget(false);
                      setTargetCode(lang.code);
                      triggerImmediate({ dstCode: lang.code, isCustomDst: false });
                    }}
                  >
                    {lang.short}
                  </button>
                ))}
                {allowCustom && (
                  <input
                    type="text"
                    class={`tr-custom-lang${useCustomTarget ? " active" : ""}`}
                    placeholder="Other…"
                    aria-label="Custom target language"
                    value={customTarget}
                    onFocus={() => setUseCustomTarget(true)}
                    onInput={(e) => {
                      const val = e.currentTarget.value;
                      const active = Boolean(val.trim());
                      setCustomTarget(val);
                      setUseCustomTarget(active);
                      if (active) {
                        triggerImmediate({ customDst: val, isCustomDst: true }, 380);
                      }
                    }}
                  />
                )}
              </div>
            </div>
          </div>

          <ErrorBanner message={error} onDismiss={() => setError("")} />

          <div class="tr-panes">
            <section class="tr-pane">
              <div class="tr-pane-hdr">
                <span>{resolveSourceLabel()}</span>
                {sourceText && (
                  <button
                    type="button"
                    class="tr-pane-action"
                    onClick={() => {
                      clearTimer();
                      abortRef.current?.abort();
                      inFlightTextRef.current = "";
                      lastCompletedTextRef.current = "";
                      setSourceText("");
                      setCommittedOutput("");
                      setIncomingOutput("");
                      setTimings(null);
                      setCadenceInfo(null);
                      lastCompletedKeyRef.current = "";
                    }}
                  >
                    Clear
                  </button>
                )}
              </div>
              <textarea
                class="tr-textarea"
                placeholder={
                  liveMode
                    ? `Start typing to translate live to ${resolveTargetLabel()}…`
                    : `Enter text to translate to ${resolveTargetLabel()}… (Enter to translate)`
                }
                value={sourceText}
                onCompositionStart={() => {
                  composingRef.current = true;
                  clearTimer();
                }}
                onCompositionEnd={(e) => {
                  composingRef.current = false;
                  const val = e.currentTarget.value;
                  setSourceText(val);
                  scheduleLiveTranslation(val, "insertCompositionText", e.currentTarget.selectionStart);
                }}
                onInput={(e) => {
                  const val = e.currentTarget.value;
                  setSourceText(val);
                  scheduleLiveTranslation(val, e.inputType || "insertText", e.currentTarget.selectionStart);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !composingRef.current) {
                    e.preventDefault();
                    clearTimer();
                    runTranslation(sourceText, { force: true, abortExisting: true });
                  }
                }}
              />
              <div class="tr-pane-ftr">
                <span class="tr-char-count">
                  {sourceText.length} chars
                  {liveMode && cadenceInfo
                    ? ` · ${cadenceInfo.eagerNow ? "live" : `${cadenceInfo.stopDelayMs}ms`}`
                    : ""}
                </span>
                <button
                  type="button"
                  class={`btn-send${streaming ? " streaming" : ""}`}
                  disabled={(!deployment || !sourceText.trim()) && !streaming}
                  onClick={() => {
                    clearTimer();
                    if (streaming) {
                      abortRef.current?.abort();
                    } else {
                      runTranslation(sourceText, { force: true, abortExisting: true });
                    }
                  }}
                >
                  {streaming ? "Stop" : "Translate"}
                </button>
              </div>
            </section>

            <section class="tr-pane tr-pane-out">
              <div class="tr-pane-hdr">
                <span>
                  {resolveTargetLabel()}
                  {streaming && display.softTail ? (
                    <span class="tr-updating"> · syncing…</span>
                  ) : null}
                </span>
                <button
                  type="button"
                  class="tr-pane-action"
                  disabled={!copyableText}
                  onClick={handleCopyOutput}
                >
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
              <div class={`tr-output${display.showCursor ? " streaming" : ""}`}>
                {display.confirmed || display.softTail ? (
                  <>
                    <span>{display.confirmed}</span>
                    {display.softTail && <span class="tr-soft-tail">{display.softTail}</span>}
                  </>
                ) : (
                  <span class="tr-placeholder">
                    {streaming ? "Translating…" : "Translation will appear here"}
                  </span>
                )}
              </div>
              <div class="tr-pane-ftr">
                <MetricsLine
                  live={streaming}
                  timings={timings}
                  liveStats={liveStats}
                  finishReason={finishReason}
                />
              </div>
            </section>
          </div>

          {history.length > 0 && (
            <section class="tr-history">
              <div class="tr-history-hdr">
                <span>Recent</span>
                <button type="button" class="tr-pane-action" onClick={() => setHistory([])}>
                  Clear
                </button>
              </div>
              <div class="tr-history-list">
                {history.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    class="tr-history-item"
                    onClick={() => {
                      clearTimer();
                      abortRef.current?.abort();
                      inFlightTextRef.current = "";
                      lastCompletedTextRef.current = item.sourceText.trim();
                      setSourceText(item.sourceText);
                      setCommittedOutput(item.outputText);
                      setIncomingOutput("");
                      setTimings(item.timings);
                      lastCompletedKeyRef.current = `${deployment?.url || ""}|${item.sourceLabel}|${item.targetLabel}|${promptStyle}|${item.sourceText.trim()}`;
                    }}
                  >
                    <span class="tr-hist-dir">{item.sourceLabel} → {item.targetLabel}</span>
                    <span class="tr-hist-src">{item.sourceText}</span>
                    <span class="tr-hist-dst">{item.outputText}</span>
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>

      <footer class="tr-footer">
        <DeploymentBar
          deployments={deployments}
          activeDeployment={deployment}
          onSelect={onSelectDeployment}
        />
      </footer>
    </div>
  );
}
