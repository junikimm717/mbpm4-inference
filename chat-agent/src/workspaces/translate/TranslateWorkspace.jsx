import { useState, useEffect, useRef } from "preact/hooks";
import { streamSSE } from "../../lib/api.js";
import { DeploymentBar } from "../../components/DeploymentBar.jsx";
import { ErrorBanner } from "../../components/ErrorBanner.jsx";
import { MetricsLine } from "../../components/MetricsLine.jsx";
import { buildTranslationRequest } from "./promptBuilders.js";
import { createAdaptiveDebouncer } from "./adaptiveDebounce.js";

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
  const [outputText, setOutputText] = useState("");
  const [pendingFresh, setPendingFresh] = useState(false); // true while prefilling replacement
  const [timings, setTimings] = useState(null);
  const [liveStats, setLiveStats] = useState(null);
  const [finishReason, setFinishReason] = useState(null);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [history, setHistory] = useState([]);
  const [lastDelayInfo, setLastDelayInfo] = useState(null);

  const debouncerRef = useRef(null);
  if (!debouncerRef.current) debouncerRef.current = createAdaptiveDebouncer();

  const timerRef = useRef(null);
  const abortRef = useRef(null);
  const reqIdRef = useRef(0);
  const composingRef = useRef(false);
  const lastCompletedKeyRef = useRef("");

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

  // Keep selected codes valid when switching to a deployment with different languages.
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
      srcCode = sourceCode,
      dstCode = targetCode,
      customDst = customTarget,
      isCustomDst = useCustomTarget,
      force = false,
    } = {},
  ) {
    if (!deployment) {
      setError("No local LLM deployment is running. Start one with `make translate`.");
      return;
    }

    const text = textRaw.trim();
    if (!text) {
      abortRef.current?.abort();
      setOutputText("");
      setTimings(null);
      setPendingFresh(false);
      lastCompletedKeyRef.current = "";
      return;
    }

    const sourceLabel = resolveSourceLabel(srcCode);
    const targetLabel = resolveTargetLabel(dstCode, customDst, isCustomDst);
    const reqKey = `${deployment.url}|${sourceLabel}|${targetLabel}|${promptStyle}|${text}`;
    if (!force && reqKey === lastCompletedKeyRef.current) return;

    // Cancel any stale in-flight request before launching the latest one.
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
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
    // Double-buffered output: keep prior translation visible until the first new token arrives.
    setPendingFresh(true);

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
          opts: { upstream: deployment.url, model: deployment.modelId },
        },
        {
          signal: ctrl.signal,
          onDelta: ({ content, timings: t }) => {
            if (reqIdRef.current !== myReqId) return;
            if (t) liveTimings = t;
            if (content) {
              if (!firstTokAt) {
                firstTokAt = performance.now();
                setPendingFresh(false);
              }
              tokCount += 1;
              fullText += content;
              setOutputText(fullText);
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
        setStreaming(false);
        setPendingFresh(false);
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
        // Coalesce incremental live-typing updates into the top history item instead of spamming.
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
    }
  }

  function scheduleLiveTranslation(nextText, inputType = "insertText") {
    clearTimer();
    if (!liveMode || !deployment) return;

    if (!nextText.trim()) {
      abortRef.current?.abort();
      setOutputText("");
      setTimings(null);
      setPendingFresh(false);
      setLastDelayInfo(null);
      lastCompletedKeyRef.current = "";
      return;
    }

    const decision = debouncerRef.current.nextDelay(nextText, {
      inputType,
      composing: composingRef.current,
    });
    if (!decision) return;

    setLastDelayInfo(decision);
    if (decision.delayMs === 0) {
      runTranslation(nextText);
    } else {
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        runTranslation(nextText);
      }, decision.delayMs);
    }
  }

  function triggerImmediate(overrides = {}, delayMs = 0) {
    clearTimer();
    const text = overrides.text !== undefined ? overrides.text : sourceText;
    if (!liveMode || !deployment || !text.trim()) return;
    if (delayMs === 0) {
      runTranslation(text, overrides);
    } else {
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        runTranslation(text, overrides);
      }, delayMs);
    }
  }

  function handleSwap() {
    if (useCustomTarget || sourceCode === "auto") return;
    clearTimer();
    abortRef.current?.abort();
    const nextSrc = targetCode;
    const nextDst = sourceCode;
    setSourceCode(nextSrc);
    setTargetCode(nextDst);
    if (outputText.trim()) {
      const nextText = outputText;
      setSourceText(nextText);
      lastCompletedKeyRef.current = "";
      triggerImmediate({ text: nextText, srcCode: nextSrc, dstCode: nextDst });
    }
  }

  async function handleCopyOutput() {
    if (!outputText) return;
    try {
      await navigator.clipboard.writeText(outputText);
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
            title="Translate automatically as you type with adaptive debouncing"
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
                        triggerImmediate({ customDst: val, isCustomDst: true }, 420);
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
                      setSourceText("");
                      setOutputText("");
                      setTimings(null);
                      setPendingFresh(false);
                      setLastDelayInfo(null);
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
                    ? `Type or paste to translate to ${resolveTargetLabel()}…`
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
                  scheduleLiveTranslation(val, "insertCompositionText");
                }}
                onInput={(e) => {
                  const val = e.currentTarget.value;
                  setSourceText(val);
                  scheduleLiveTranslation(val, e.inputType || "insertText");
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !composingRef.current) {
                    e.preventDefault();
                    clearTimer();
                    runTranslation(sourceText, { force: true });
                  }
                }}
              />
              <div class="tr-pane-ftr">
                <span class="tr-char-count">
                  {sourceText.length} chars
                  {liveMode && lastDelayInfo
                    ? ` · auto ${lastDelayInfo.delayMs}ms`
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
                      runTranslation(sourceText, { force: true });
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
                  {pendingFresh && outputText ? (
                    <span class="tr-updating"> · updating…</span>
                  ) : null}
                </span>
                <button
                  type="button"
                  class="tr-pane-action"
                  disabled={!outputText}
                  onClick={handleCopyOutput}
                >
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
              <div
                class={`tr-output${streaming && !pendingFresh ? " streaming" : ""}${pendingFresh && outputText ? " stale" : ""}`}
              >
                {outputText || (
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
                      setSourceText(item.sourceText);
                      setOutputText(item.outputText);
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
