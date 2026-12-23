import { fmtRate } from "../lib/format.js";

/**
 * Displays live or completed generation timings (tok/s, token count, prefill,
 * TTFT, elapsed time, and speculative draft acceptance).
 */
export function MetricsLine({ timings, live = false, liveStats = null, finishReason = null }) {
  if (live) {
    if (timings && timings.predicted_n > 0) {
      const tps = timings.predicted_per_second
        ? fmtRate(timings.predicted_per_second)
        : (timings.predicted_ms > 0 ? fmtRate((1000 * timings.predicted_n) / timings.predicted_ms) : "?");
      const prefill = timings.prompt_n > 0 && timings.prompt_ms > 0
        ? fmtRate((1000 * timings.prompt_n) / timings.prompt_ms)
        : null;
      const draftAcc = timings.draft_n && timings.draft_n_accepted !== undefined
        ? Math.round((100 * timings.draft_n_accepted) / timings.draft_n)
        : null;

      return (
        <div class="msg-meta">
          <span class="meta-item"><span class="meta-val tps">{tps} t/s</span></span>
          <span class="meta-item"><span class="meta-val">{timings.predicted_n} tok</span></span>
          {prefill && <span class="meta-item">prefill <span class="meta-val">{prefill} t/s</span></span>}
          {draftAcc !== null && <span class="meta-item">draft <span class="meta-val">{draftAcc}%</span></span>}
          <span class="meta-item">live</span>
        </div>
      );
    }

    if (liveStats) {
      if (!liveStats.firstTokAt) {
        return (
          <div class="msg-meta">
            <span class="meta-item">
              prefilling… <span class="meta-val">{liveStats.waitSec.toFixed(1)}s</span>
            </span>
          </div>
        );
      }
      return (
        <div class="msg-meta">
          <span class="meta-item"><span class="meta-val tps">~{fmtRate(liveStats.approxTps)} t/s</span></span>
          <span class="meta-item"><span class="meta-val">{liveStats.tokCount} tok</span></span>
          <span class="meta-item">live</span>
        </div>
      );
    }
    return null;
  }

  if (!timings) return null;

  const tps = timings.predicted_n > 0 && timings.predicted_ms > 0
    ? fmtRate((1000 * timings.predicted_n) / timings.predicted_ms)
    : null;
  const prefill = timings.prompt_n > 0 && timings.prompt_ms > 0
    ? fmtRate((1000 * timings.prompt_n) / timings.prompt_ms)
    : null;
  const draftAcc = timings.draft_n && timings.draft_n_accepted !== undefined
    ? Math.round((100 * timings.draft_n_accepted) / timings.draft_n)
    : null;

  return (
    <div class="msg-meta">
      {tps && <span class="meta-item"><span class="meta-val tps">{tps} t/s</span></span>}
      {timings.predicted_n > 0 && <span class="meta-item"><span class="meta-val">{timings.predicted_n} tok</span></span>}
      {typeof timings.ttft_ms === "number" && (
        <span class="meta-item">TTFT <span class="meta-val">{Math.round(timings.ttft_ms)}ms</span></span>
      )}
      {prefill && <span class="meta-item">prefill <span class="meta-val">{prefill} t/s</span></span>}
      {timings.elapsed_ms > 0 && (
        <span class="meta-item">
          <span class="meta-val">
            {timings.elapsed_ms < 1000
              ? `${Math.round(timings.elapsed_ms)}ms`
              : `${(timings.elapsed_ms / 1000).toFixed(1)}s`}
          </span>
        </span>
      )}
      {draftAcc !== null && <span class="meta-item">draft <span class="meta-val">{draftAcc}%</span></span>}
      {finishReason === "aborted" && <span class="meta-item"><span class="meta-val">stopped</span></span>}
    </div>
  );
}
