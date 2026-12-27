import { useState, useEffect, useLayoutEffect, useMemo, useRef } from "preact/hooks";
import { api, streamSSE } from "../../lib/api.js";
import { createTurnTracker } from "../../lib/telemetry.js";
import { extractPlainText } from "../../lib/format.js";
import {
  DEFAULT_REASONING_PROFILE,
  REASONING_PROFILES,
  normalizeReasoningProfile,
} from "../../lib/profiles.js";
import { ErrorBanner } from "../../components/ErrorBanner.jsx";
import { HwStatus } from "../../components/HwStatus.jsx";
import { MarkdownView } from "../../components/MarkdownView.jsx";
import { ThinkingBlock } from "../../components/ThinkingBlock.jsx";
import { MetricsLine } from "../../components/MetricsLine.jsx";
import { ImageLightbox } from "../../components/ImageLightbox.jsx";
import { Sidebar } from "./Sidebar.jsx";
import { MessageItem } from "./MessageItem.jsx";
import { Composer } from "./Composer.jsx";

export function ChatWorkspace({
  deployment,
  deployments,
  guiError,
  onSelectDeployment,
  nativeWorkspace,
  onSwitchWorkspace,
}) {
  const [sessions, setSessions] = useState([]);
  const [currentId, setCurrentId] = useState(null);
  const [session, setSession] = useState(null);
  const [temporary, setTemporary] = useState(false);

  const [titleDraft, setTitleDraft] = useState("New chat");
  const [sysOpen, setSysOpen] = useState(false);
  const [sysPrompt, setSysPrompt] = useState("");
  const [reasoningProfile, setReasoningProfile] = useState(DEFAULT_REASONING_PROFILE);

  const [inputText, setInputText] = useState("");
  const [attachments, setAttachments] = useState([]);
  const [error, setError] = useState("");
  const [lightboxSrc, setLightboxSrc] = useState(null);

  const [streaming, setStreaming] = useState(false);
  const [streamBubble, setStreamBubble] = useState(null);
  const [showScrollBtn, setShowScrollBtn] = useState(false);

  const messagesRef = useRef(null);
  const autoScrollRef = useRef(true);
  const programmaticScrollRef = useRef(false);
  const smoothScrollRef = useRef(false);
  const lastScrollTopRef = useRef(0);
  const lastTouchYRef = useRef(null);
  const abortRef = useRef(null);

  // ── Scroll behavior (race-free during streaming; never hijacks upward scroll) ──
  function distanceFromBottom() {
    const el = messagesRef.current;
    if (!el) return 0;
    return Math.max(0, el.scrollHeight - el.scrollTop - el.clientHeight);
  }

  function scrollToBottom(force = false) {
    const el = messagesRef.current;
    if (!el) return;
    if (force) {
      autoScrollRef.current = true;
      smoothScrollRef.current = false;
    }
    if (!autoScrollRef.current) {
      setShowScrollBtn(distanceFromBottom() >= 120);
      return;
    }
    programmaticScrollRef.current = true;
    el.scrollTop = el.scrollHeight;
    lastScrollTopRef.current = el.scrollTop;
    setShowScrollBtn(false);
    // Keep guard until after any async scroll event queued by the assignment above
    requestAnimationFrame(() => {
      programmaticScrollRef.current = false;
    });
  }

  useLayoutEffect(() => {
    if (autoScrollRef.current) scrollToBottom(false);
  }, [session?.id, session?.messages?.length, streamBubble?.text?.length, streamBubble?.reasoning?.length]);

  // ── Session loading & lifecycle ─────────────────────────────────────────
  async function refreshSessions() {
    try {
      const list = await api.listSessions();
      setSessions(list);
      return list;
    } catch {
      return [];
    }
  }

  async function openSession(id) {
    if (abortRef.current) abortRef.current.abort();
    setError("");
    setTemporary(false);
    setCurrentId(id);
    setSysOpen(false);

    if (!id) {
      setSession(null);
      setTitleDraft("New chat");
      setSysPrompt("");
      setReasoningProfile(DEFAULT_REASONING_PROFILE);
      return;
    }

    try {
      const loaded = await api.getSession(id);
      const prof = normalizeReasoningProfile(loaded.reasoningProfile);
      setSession(loaded);
      setTitleDraft(loaded.title || "New chat");
      setSysPrompt(loaded.system || "");
      setReasoningProfile(prof);
      requestAnimationFrame(() => scrollToBottom(true));
    } catch {
      setCurrentId(null);
      setSession(null);
      setTitleDraft("New chat");
      setSysPrompt("");
      setReasoningProfile(DEFAULT_REASONING_PROFILE);
    }
  }

  useEffect(() => {
    let active = true;
    refreshSessions().then((list) => {
      if (active && list.length > 0) openSession(list[0].id);
    });
    return () => {
      active = false;
      abortRef.current?.abort();
    };
  }, []);

  async function handleNewChat() {
    try {
      const created = await api.createSession({ reasoningProfile });
      await refreshSessions();
      await openSession(created.id);
    } catch (e) {
      setError(e.message);
    }
  }

  function handleTempChat() {
    if (abortRef.current) abortRef.current.abort();
    setError("");
    setTemporary(true);
    setCurrentId(null);
    setSysOpen(false);
    setSysPrompt("");
    setTitleDraft("Temporary chat");
    setSession({
      id: null,
      title: "Temporary chat",
      messages: [],
      system: "",
      reasoningProfile,
    });
  }

  async function handleSaveTemp() {
    if (!temporary || !session || streaming) return;
    const firstUser = session.messages.find((m) => m.role === "user");
    const raw = firstUser ? extractPlainText(firstUser.content).replace(/\s+/g, " ").trim() : "";
    const title = raw ? (raw.length > 48 ? `${raw.slice(0, 48).trimEnd()}…` : raw) : "Saved chat";
    try {
      const saved = await api.createSession({
        title,
        system: sysPrompt,
        messages: session.messages,
        reasoningProfile,
      });
      await refreshSessions();
      await openSession(saved.id);
    } catch (e) {
      setError(`Failed to save chat: ${e.message}`);
    }
  }

  async function handleDeleteSession(id) {
    if (streaming && !temporary && currentId === id) {
      abortRef.current?.abort();
    }
    await api.deleteSession(id);
    if (!temporary && currentId === id) await openSession(null);
    await refreshSessions();
  }

  async function commitTitle() {
    if (temporary || !currentId || !session) return;
    const clean = titleDraft.trim() || "Untitled";
    setTitleDraft(clean);
    if (clean === session.title) return;
    await api.updateSession(currentId, { title: clean });
    setSession((prev) => (prev ? { ...prev, title: clean } : prev));
    await refreshSessions();
  }

  async function commitSystemPrompt() {
    if (temporary) {
      setSession((prev) => (prev ? { ...prev, system: sysPrompt } : prev));
      return;
    }
    if (!currentId || !session || sysPrompt === (session.system || "")) return;
    await api.updateSession(currentId, { system: sysPrompt });
    setSession((prev) => (prev ? { ...prev, system: sysPrompt } : prev));
  }

  async function handleSelectReasoningProfile(nextId) {
    const next = normalizeReasoningProfile(nextId);
    setReasoningProfile(next);
    if (temporary) {
      setSession((prev) => (prev ? { ...prev, reasoningProfile: next } : prev));
      return;
    }
    if (!currentId || !session) return;
    setSession((prev) => (prev ? { ...prev, reasoningProfile: next } : prev));
    try {
      await api.updateSession(currentId, { reasoningProfile: next });
    } catch { /* non-fatal; will also persist on next message */ }
  }

  // ── Streaming execution ─────────────────────────────────────────────────
  async function runStream({
    sessionId,
    isTemp,
    tempMessages,
    content,
    system,
    editIdx = -1,
    completeOnly = false,
  }) {
    const profileSpec = REASONING_PROFILES[normalizeReasoningProfile(reasoningProfile)];
    const reqOpts = {
      ...(deployment ? { upstream: deployment.url, model: deployment.modelId } : {}),
      ...profileSpec.opts,
      reasoningProfile: profileSpec.id,
    };

    let url;
    let payload;
    if (isTemp) {
      url = "/api/chat/stream";
      payload = {
        system: system ?? sysPrompt,
        messages: tempMessages.map((m) => ({ role: m.role, content: m.content })),
        opts: reqOpts,
      };
    } else if (editIdx >= 0) {
      url = `/api/sessions/${encodeURIComponent(sessionId)}/edit/${editIdx}`;
      payload = { content, retrigger: true, opts: reqOpts };
    } else if (completeOnly) {
      url = `/api/sessions/${encodeURIComponent(sessionId)}/complete`;
      payload = { opts: reqOpts };
    } else {
      url = `/api/sessions/${encodeURIComponent(sessionId)}/messages`;
      payload = { content, system, reasoningProfile: profileSpec.id, opts: reqOpts };
    }

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    autoScrollRef.current = true;
    setStreaming(true);

    const reqStart = performance.now();
    let firstTokAt = 0;
    let tokCount = 0;
    let fullText = "";
    let fullReasoning = "";
    let liveTimings = null;
    const tracker = createTurnTracker();
    let finalMeta = null;
    let streamErr = null;
    let aborted = false;

    let dirty = false;
    let rafId = 0;
    let timerId = 0;
    let lastPaintAt = 0;

    const minPaintGap = () => {
      const n = fullText.length + fullReasoning.length;
      if (n > 40000) return 64;
      if (n > 12000) return 48;
      return 32;
    };

    const paint = () => {
      const now = performance.now();
      const waitSec = (now - reqStart) / 1000;
      const genSec = firstTokAt ? Math.max((now - firstTokAt) / 1000, 0.001) : 0.001;
      const snap = tracker.snapshot();
      setStreamBubble({
        text: fullText,
        reasoning: fullReasoning,
        timings: liveTimings,
        liveStats: {
          firstTokAt,
          tokCount,
          waitSec,
          approxTps: tokCount / genSec,
          liveGear: snap.liveGear,
          gearHist: snap.gearHist,
        },
      });
    };

    const flushPaint = () => {
      rafId = 0;
      timerId = 0;
      dirty = false;
      lastPaintAt = performance.now();
      paint();
    };

    const schedulePaint = () => {
      dirty = true;
      if (rafId || timerId) return;
      const elapsed = performance.now() - lastPaintAt;
      const gap = minPaintGap();
      if (elapsed >= gap) {
        rafId = requestAnimationFrame(flushPaint);
      } else {
        timerId = setTimeout(() => {
          timerId = 0;
          if (dirty) rafId = requestAnimationFrame(flushPaint);
        }, gap - elapsed);
      }
    };

    flushPaint();
    const ticker = setInterval(() => {
      if (!firstTokAt || (performance.now() - lastPaintAt >= 250 && !rafId && !timerId)) {
        flushPaint();
      }
    }, 150);

    try {
      await streamSSE(url, payload, {
        signal: ctrl.signal,
        onDelta: ({ content: c, reasoning: r, timings }) => {
          if (timings) {
            liveTimings = timings;
            const isThink = Boolean(r || (fullReasoning && !fullText));
            tracker.onTimings(timings, isThink);
          }
          if (c || r) {
            if (!firstTokAt) firstTokAt = performance.now();
            tokCount += 1;
            if (r) fullReasoning += r;
            if (c) fullText += c;
            schedulePaint();
          }
        },
        onMeta: (meta) => {
          finalMeta = meta;
        },
        onError: (msg) => {
          streamErr = msg;
          setError(msg);
        },
      });
    } catch (e) {
      if (e.name === "AbortError") {
        aborted = true;
      } else {
        streamErr = e.message || String(e);
        setError(streamErr);
      }
    } finally {
      clearInterval(ticker);
      if (rafId) cancelAnimationFrame(rafId);
      if (timerId) clearTimeout(timerId);
      abortRef.current = null;
    }

    const savedScrollTop = messagesRef.current?.scrollTop ?? 0;
    const shouldStick = autoScrollRef.current;

    if (isTemp) {
      if (streamErr && !fullText && !fullReasoning) {
        if (editIdx < 0 && !completeOnly) {
          setSession((prev) => {
            if (!prev) return prev;
            const msgs = prev.messages.slice();
            if (msgs.length > 0 && msgs[msgs.length - 1].role === "user") msgs.pop();
            return { ...prev, messages: msgs };
          });
        }
      } else {
        const elapsed = Math.round(performance.now() - reqStart);
        const t = finalMeta?.timings || liveTimings;
        const extra = tracker.finalize(Boolean(fullReasoning && !fullText));
        const asstMsg = {
          role: "assistant",
          content: fullText,
          timestamp: Date.now(),
          timings: t
            ? {
                ...t,
                ...(extra.gear_hist && !t.gear_hist ? { gear_hist: extra.gear_hist } : {}),
                ...(extra.series && !t.series ? { series: extra.series } : {}),
                elapsed_ms: finalMeta?.elapsed_ms ?? elapsed,
                ttft_ms: finalMeta?.ttft_ms,
              }
            : { elapsed_ms: elapsed, ttft_ms: finalMeta?.ttft_ms },
          finishReason: aborted ? "aborted" : finalMeta?.finish_reason,
        };
        if (fullReasoning) asstMsg.reasoning = fullReasoning;
        setSession((prev) => (prev ? { ...prev, messages: [...prev.messages, asstMsg] } : prev));
      }
      setStreamBubble(null);
      setStreaming(false);
    } else if (sessionId) {
      let updated = null;
      try {
        updated = await api.getSession(sessionId);
      } catch { /* ignore */ }
      // Swap streamBubble -> persisted message in the same render tick to avoid scroll jump
      if (updated) {
        setSession(updated);
        setTitleDraft(updated.title || "New chat");
      }
      setStreamBubble(null);
      setStreaming(false);
      await refreshSessions();
    } else {
      setStreamBubble(null);
      setStreaming(false);
    }

    requestAnimationFrame(() => {
      if (shouldStick) {
        scrollToBottom(true);
      } else if (messagesRef.current) {
        programmaticScrollRef.current = true;
        messagesRef.current.scrollTop = savedScrollTop;
        lastScrollTopRef.current = messagesRef.current.scrollTop;
        requestAnimationFrame(() => {
          programmaticScrollRef.current = false;
        });
      }
    });
  }

  // ── User actions ────────────────────────────────────────────────────────
  async function handleSend() {
    if (streaming) return;
    if (!deployment) {
      setError("No local LLM deployment is running. Start one with `make serve` or `make translate`.");
      return;
    }

    const trimmed = inputText.trim();
    if (!trimmed && attachments.length === 0) return;

    const content = attachments.length === 0
      ? trimmed
      : [
          ...(trimmed ? [{ type: "text", text: trimmed }] : []),
          ...attachments.map((att) => ({ type: "image_url", image_url: { url: att.dataUrl } })),
        ];

    setError("");
    setInputText("");
    setAttachments([]);

    let targetId = currentId;
    let baseSession = session;

    try {
      if (!temporary && (!targetId || !baseSession)) {
        const created = await api.createSession({ system: sysPrompt, reasoningProfile });
        targetId = created.id;
        baseSession = created;
        setCurrentId(created.id);
        await refreshSessions();
      }
    } catch (e) {
      setError(e.message);
      return;
    }

    const userMsg = { role: "user", content, timestamp: Date.now() };
    const nextMessages = [...(baseSession?.messages || []), userMsg];
    setSession({
      ...(baseSession || { id: null, title: "Temporary chat" }),
      system: sysPrompt,
      messages: nextMessages,
    });
    requestAnimationFrame(() => scrollToBottom(true));

    await runStream({
      sessionId: targetId,
      isTemp: temporary,
      tempMessages: nextMessages,
      content,
      system: sysPrompt,
    });
  }

  async function handleSaveEdit(idx, newContent, resend) {
    if (streaming || !session) return;
    setError("");
    if (temporary) {
      const msgs = resend ? session.messages.slice(0, idx + 1) : session.messages.slice();
      msgs[idx] = { ...msgs[idx], content: newContent, edited: true };
      setSession({ ...session, messages: msgs });
      if (resend) {
        await runStream({ isTemp: true, tempMessages: msgs, editIdx: idx });
      }
      return;
    }

    if (!resend) {
      const updated = await api.editMessageOnly(currentId, idx, newContent);
      setSession(updated);
      await refreshSessions();
      return;
    }

    const msgs = session.messages.slice(0, idx + 1);
    msgs[idx] = { ...msgs[idx], content: newContent, edited: true };
    setSession({ ...session, messages: msgs });
    await runStream({ sessionId: currentId, isTemp: false, content: newContent, editIdx: idx });
  }

  async function handleRegenerate(idx) {
    if (streaming || !session) return;
    setError("");
    if (temporary) {
      const msgs = session.messages.slice(0, idx);
      setSession({ ...session, messages: msgs });
      await runStream({ isTemp: true, tempMessages: msgs, completeOnly: true });
      return;
    }
    const updated = await api.revertSession(currentId, idx);
    setSession(updated);
    await runStream({ sessionId: currentId, isTemp: false, completeOnly: true });
  }

  async function handleRevert(idx) {
    if (streaming || !session) return;
    if (!window.confirm(`Revert conversation? Keeps messages 1–${idx + 1} and discards later ones.`)) {
      return;
    }
    if (temporary) {
      setSession({ ...session, messages: session.messages.slice(0, idx + 1) });
      return;
    }
    const updated = await api.revertSession(currentId, idx + 1);
    setSession(updated);
    await refreshSessions();
  }

  async function handleDeleteLastUser(idx) {
    if (streaming || !session) return;
    if (temporary) {
      const msgs = session.messages.slice();
      msgs.splice(idx, 1);
      setSession({ ...session, messages: msgs });
      return;
    }
    const updated = await api.revertSession(currentId, idx);
    setSession(updated);
    await refreshSessions();
  }

  const messages = session?.messages || [];

  // Keep stable ref-backed callbacks so streaming paints never re-diff historical MessageItems
  const actionsRef = useRef({});
  actionsRef.current = {
    onSaveEdit: handleSaveEdit,
    onRegenerate: handleRegenerate,
    onRevert: handleRevert,
    onDelete: handleDeleteLastUser,
  };

  const renderedMessages = useMemo(
    () =>
      messages.map((m, i) => (
        <MessageItem
          key={`${session?.id || "tmp"}-${i}`}
          message={m}
          index={i}
          total={messages.length}
          streaming={streaming}
          onImageClick={setLightboxSrc}
          onSaveEdit={(...args) => actionsRef.current.onSaveEdit(...args)}
          onRegenerate={(...args) => actionsRef.current.onRegenerate(...args)}
          onRevert={(...args) => actionsRef.current.onRevert(...args)}
          onDelete={(...args) => actionsRef.current.onDelete(...args)}
        />
      )),
    [messages, session?.id, streaming],
  );

  return (
    <div class="app">
      <Sidebar
        sessions={sessions}
        currentId={currentId}
        temporary={temporary}
        activeDeployment={deployment}
        guiError={guiError}
        onNewChat={handleNewChat}
        onTempChat={handleTempChat}
        onSelectSession={openSession}
        onDeleteSession={handleDeleteSession}
      />

      <main class="main">
        <header class="chat-header">
          <div class="chat-header-left">
            {temporary ? (
              <>
                <span class="temp-badge">Temporary</span>
                {messages.length > 0 && (
                  <button
                    type="button"
                    class="hdr-btn"
                    title="Save this temporary chat to disk"
                    onClick={handleSaveTemp}
                  >
                    Save
                  </button>
                )}
              </>
            ) : (
              <input
                type="text"
                class="chat-title-input"
                value={titleDraft}
                title="Click to rename"
                onInput={(e) => setTitleDraft(e.currentTarget.value)}
                onBlur={commitTitle}
                onKeyDown={(e) => {
                  if (e.key === "Enter") e.currentTarget.blur();
                }}
              />
            )}
          </div>

          <div class="chat-header-right">
            <HwStatus streaming={streaming} />
            <div class="mode-toggle" role="group" aria-label="Reasoning profile">
              {Object.values(REASONING_PROFILES).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  class={`mode-toggle-btn${reasoningProfile === p.id ? " active" : ""}`}
                  title={p.title}
                  disabled={streaming}
                  onClick={() => handleSelectReasoningProfile(p.id)}
                >
                  <span>{p.label}</span>
                  <span class="mode-toggle-detail">{p.detail}</span>
                </button>
              ))}
            </div>
            {nativeWorkspace && nativeWorkspace.id !== "chat" && (
              <button
                type="button"
                class="hdr-btn"
                title={`Switch back to ${nativeWorkspace.label} view`}
                onClick={() => onSwitchWorkspace(nativeWorkspace.id)}
              >
                {nativeWorkspace.label} view
              </button>
            )}
            <button
              type="button"
              class={`hdr-btn${sysPrompt.trim() ? " has-value" : ""}`}
              title="Set system prompt"
              onClick={() => setSysOpen((v) => !v)}
            >
              System
            </button>
          </div>
        </header>

        {sysOpen && (
          <div class="sys-drawer">
            <div class="sys-drawer-inner">
              <textarea
                rows={2}
                placeholder="System prompt (optional)…"
                value={sysPrompt}
                onInput={(e) => setSysPrompt(e.currentTarget.value)}
                onBlur={commitSystemPrompt}
              />
            </div>
          </div>
        )}

        <div
          ref={messagesRef}
          class="messages"
          onScroll={() => {
            const el = messagesRef.current;
            if (!el) return;
            const top = el.scrollTop;
            const prevTop = lastScrollTopRef.current;
            lastScrollTopRef.current = top;
            const dist = distanceFromBottom();

            if (smoothScrollRef.current) {
              if (dist <= 24) {
                smoothScrollRef.current = false;
                autoScrollRef.current = true;
                setShowScrollBtn(false);
              }
              return;
            }

            if (programmaticScrollRef.current) {
              setShowScrollBtn(false);
              return;
            }

            // Only disengage auto-scroll on genuine upward scroll movement,
            // never merely because scrollHeight grew during streaming.
            if (top < prevTop - 2 && dist > 48) {
              autoScrollRef.current = false;
            } else if (dist <= 24) {
              autoScrollRef.current = true;
            }
            setShowScrollBtn(dist >= 120);
          }}
          onWheel={(e) => {
            if (e.deltaY < 0) {
              smoothScrollRef.current = false;
              autoScrollRef.current = false;
            }
          }}
          onTouchStart={(e) => {
            lastTouchYRef.current = e.touches?.[0]?.clientY ?? null;
          }}
          onTouchMove={(e) => {
            const y = e.touches?.[0]?.clientY ?? null;
            if (y !== null && lastTouchYRef.current !== null && y > lastTouchYRef.current + 4) {
              smoothScrollRef.current = false;
              autoScrollRef.current = false;
            }
            lastTouchYRef.current = y;
          }}
        >
          <div class="messages-inner">
            {messages.length === 0 && !streamBubble ? (
              <div class="empty-state">
                <p>{temporary ? "Temporary chat — not saved to disk." : ""}</p>
              </div>
            ) : (
              <>
                {renderedMessages}

                {streamBubble && (
                  <div class="msg" data-role="assistant">
                    <div class="msg-body">
                      {streamBubble.reasoning && (
                        <ThinkingBlock
                          text={streamBubble.reasoning}
                          streaming
                          hasAnswer={Boolean(streamBubble.text)}
                        />
                      )}
                      <MarkdownView
                        text={streamBubble.text}
                        className="msg-text streaming"
                        streaming
                      />
                    </div>
                    <div class="msg-footer">
                      <MetricsLine
                        live
                        timings={streamBubble.timings}
                        liveStats={streamBubble.liveStats}
                      />
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {showScrollBtn && (
          <button
            type="button"
            class="scroll-bottom"
            title="Scroll to bottom"
            onClick={() => {
              if (streaming) {
                scrollToBottom(true);
              } else {
                autoScrollRef.current = true;
                smoothScrollRef.current = true;
                messagesRef.current?.scrollTo({
                  top: messagesRef.current.scrollHeight,
                  behavior: "smooth",
                });
              }
            }}
          >
            ↓
          </button>
        )}

        <ErrorBanner message={error} onDismiss={() => setError("")} />

        <Composer
          value={inputText}
          onChange={setInputText}
          attachments={attachments}
          onAttachmentsChange={setAttachments}
          streaming={streaming}
          deployments={deployments}
          activeDeployment={deployment}
          onSelectDeployment={onSelectDeployment}
          onSend={handleSend}
          onStop={() => abortRef.current?.abort()}
          onError={setError}
        />
      </main>

      <ImageLightbox src={lightboxSrc} onClose={() => setLightboxSrc(null)} />
    </div>
  );
}
