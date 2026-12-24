/**
 * Eager, typing-speed-adaptive scheduler + Longest-Common-Prefix (LCP) smooth
 * display buffer for live-as-you-type translation.
 *
 * Handles continuous typing, rapid deleting/backspacing, mid-sentence cursor
 * edits, pasting, and Korean/CJK IME composition cleanly:
 *
 *   1. Instant triggers (0 ms, abort stale): paste, drop, language switch, Enter.
 *   2. Eager while appending (0 ms when server idle): fires as soon as you finish
 *      a word/clause/sentence at the cursor (or >= 3 CJK chars) while idle.
 *   3. Calm delete/edit handling:
 *      - Never eager-fires on `delete*` events (e.g. holding Backspace across
 *        spaces/punctuation) and never lets key-repeat deletions pollute typing WPM.
 *      - Classifies boundaries at `cursorPos` (`selectionStart`), NOT at the end
 *        of the box — so editing mid-sentence in a paragraph ending with `.`
 *        won't trigger on every character.
 *      - Waits a calm settle delay (240..420 ms) after deletions before firing,
 *        and aborts any stale in-flight stream for the deleted text.
 *   4. Zero-thrash catch-up: while streaming, lets the current pass land and
 *      catches up at 0 ms on completion (unless the user is actively deleting).
 *   5. IME safe: defers completely while `composing === true` (Hangul/CJK).
 */

const MIN_IKI_MS = 25;
const MAX_IKI_MS = 1500;
const DELETE_COOLDOWN_MS = 350;

export function isDeleteInput(inputType = "") {
  return typeof inputType === "string" && inputType.startsWith("delete");
}

export function classifyBoundary(text, inputType = "insertText", cursorPos = null) {
  if (inputType === "insertFromPaste" || inputType === "insertFromDrop") return "paste";
  if (isDeleteInput(inputType)) return "delete";

  // Inspect text up to the cursor so mid-sentence edits don't see a trailing `.`!
  const prefix =
    typeof cursorPos === "number" && cursorPos >= 0 && cursorPos < text.length
      ? text.slice(0, cursorPos)
      : text;

  if (/[.!?。！？\n]\s*$/.test(prefix)) return "sentence";
  if (/[,;:\-—]\s*$/.test(prefix)) return "clause";
  if (/\s$/.test(prefix)) return "word";
  return "midword";
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, Math.round(v)));
}

function hasCjkChars(s) {
  return /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/.test(s);
}

/**
 * Longest-Common-Prefix smooth display buffer.
 *
 * Prevents the jarring "collapse back to 1 char and re-grow" flicker when a
 * refinement pass starts streaming over an existing live translation.
 */
export function computeSmoothDisplay(committed, incoming, streaming) {
  if (!streaming) {
    return { confirmed: committed || "", softTail: "", showCursor: false };
  }
  if (!committed) {
    return { confirmed: incoming || "", softTail: "", showCursor: Boolean(incoming) };
  }
  if (!incoming) {
    return { confirmed: "", softTail: committed, showCursor: false };
  }
  if (committed.startsWith(incoming) && incoming.length < committed.length) {
    return {
      confirmed: incoming,
      softTail: committed.slice(incoming.length),
      showCursor: false,
    };
  }
  return { confirmed: incoming, softTail: "", showCursor: true };
}

export function createAdaptiveDebouncer() {
  let lastEventAt = null;
  let lastDeleteAt = -Infinity;
  let ewmaMs = 175;
  let devMs = 45;
  let samples = 0;

  function recordKeystroke(now, inputType) {
    if (isDeleteInput(inputType)) {
      // Track when user last deleted, but don't let Backspace key-repeat (~33ms)
      // corrupt the user's typing-speed EWMA.
      lastDeleteAt = now;
      lastEventAt = now;
      return;
    }
    if (inputType === "insertFromPaste" || inputType === "insertFromDrop") {
      lastEventAt = now;
      return;
    }
    if (lastEventAt !== null) {
      const dt = now - lastEventAt;
      if (dt >= MIN_IKI_MS && dt <= MAX_IKI_MS) {
        const alpha = samples < 4 ? 0.45 : 0.25;
        if (samples === 0) {
          ewmaMs = dt;
          devMs = dt * 0.25;
        } else {
          const err = Math.abs(dt - ewmaMs);
          ewmaMs = (1 - alpha) * ewmaMs + alpha * dt;
          devMs = (1 - alpha) * devMs + alpha * err;
        }
        samples += 1;
      }
    }
    lastEventAt = now;
  }

  /**
   * Plans both eager-now execution and trailing stop-detection for an input event.
   */
  function planInput(
    text,
    {
      now = performance.now(),
      inputType = "insertText",
      cursorPos = null,
      composing = false,
      inFlight = false,
      lastDispatchedText = "",
    } = {},
  ) {
    recordKeystroke(now, inputType);

    if (composing) return null;
    const trimmed = text.trim();
    if (!trimmed) return null;

    const boundary = classifyBoundary(text, inputType, cursorPos);
    const prevTrimmed = lastDispatchedText.trim();
    const editingMiddle =
      typeof cursorPos === "number" && cursorPos >= 0 && cursorPos < text.length;

    // Paste/drop: fire immediately and abort any stale translation.
    if (boundary === "paste") {
      return {
        eagerNow: true,
        abortInFlight: true,
        cancelStaleNow: false,
        stopDelayMs: 0,
        boundary,
        ewmaMs: Math.round(ewmaMs),
      };
    }

    const p90 = ewmaMs + 1.15 * devMs;

    // Deletion (Backspace / Delete / Cut): never eager-fire while deleting!
    // Abort an obsolete in-flight stream if the user deleted a chunk, and wait a
    // calm edit-settle window so rapid backspacing or delete-then-retype coalesces cleanly.
    if (boundary === "delete") {
      const deletedChars = Math.max(0, prevTrimmed.length - trimmed.length);
      return {
        eagerNow: false,
        abortInFlight: true,
        cancelStaleNow: inFlight && (deletedChars >= 3 || !prevTrimmed.startsWith(trimmed)),
        stopDelayMs: clamp(p90 * 1.4, 260, 420),
        boundary,
        ewmaMs: Math.round(ewmaMs),
      };
    }

    const deltaChars = Math.abs(trimmed.length - prevTrimmed.length);
    const isSentenceOrClause = boundary === "sentence" || boundary === "clause";
    const isWordBoundary = boundary === "word";
    const cjkChunkReady = hasCjkChars(trimmed) && deltaChars >= 3;

    // Eager fire while typing whenever server is idle at a meaningful boundary.
    // During mid-sentence edits, require a completed word/clause boundary at the cursor.
    const eagerNow =
      !inFlight &&
      trimmed.length >= 2 &&
      trimmed !== prevTrimmed &&
      (editingMiddle
        ? isWordBoundary || isSentenceOrClause
        : isSentenceOrClause || isWordBoundary || cjkChunkReady);

    let stopDelayMs;
    if (boundary === "sentence" && !editingMiddle) {
      stopDelayMs = clamp(ewmaMs * 0.45, 35, 85);
    } else if (boundary === "clause") {
      stopDelayMs = clamp(ewmaMs * 0.75 + devMs * 0.3, 65, 160);
    } else if (boundary === "word") {
      stopDelayMs = clamp(p90 * 0.85, 80, 220);
    } else {
      stopDelayMs = clamp(p90 * 1.25, 140, 340);
    }

    const shouldAbortOnStop =
      (boundary === "sentence" && !editingMiddle) ||
      editingMiddle ||
      !trimmed.startsWith(prevTrimmed) ||
      deltaChars >= 5;

    return {
      eagerNow,
      abortInFlight: shouldAbortOnStop,
      cancelStaleNow: false,
      stopDelayMs,
      boundary,
      ewmaMs: Math.round(ewmaMs),
    };
  }

  /**
   * Called right when an in-flight translation completes to decide whether
   * to launch an immediate (0 ms) catch-up pass for text typed during streaming.
   */
  function shouldCatchUpImmediately(latestText, completedText, { now = performance.now(), cursorPos = null } = {}) {
    // Don't jump in at 0ms while the user is actively backspacing/deleting.
    if (now - lastDeleteAt < DELETE_COOLDOWN_MS) return false;

    const latest = latestText.trim();
    const completed = completedText.trim();
    if (!latest || latest === completed) return false;

    const boundary = classifyBoundary(latestText, "insertText", cursorPos);
    if (boundary !== "midword") return true;

    const delta = Math.abs(latest.length - completed.length);
    return delta >= (hasCjkChars(latest) ? 3 : 6) || !latest.startsWith(completed);
  }

  function reset() {
    lastEventAt = null;
    lastDeleteAt = -Infinity;
    ewmaMs = 175;
    devMs = 45;
    samples = 0;
  }

  return { planInput, shouldCatchUpImmediately, reset };
}
