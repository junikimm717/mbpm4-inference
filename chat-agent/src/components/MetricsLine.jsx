import { fmtRate } from "../lib/format.js";
import { GearMeter } from "./GearMeter.jsx";

function formatGearHist(hist) {
  if (!hist || typeof hist !== "object") return null;
  const order = ["1", "2", "3", "4", "5", "6", "7", "sam"];
  const parts = [];
  for (const k of order) {
    const n = hist[k];
    if (n > 0) parts.push(`${k === "sam" ? "SAM" : `G${k}`}:${n}`);
  }
  return parts.length > 0 ? `Draft gears — ${parts.join("  ")}` : null;
}

function specStats(timings, histOverride = null) {
  if (!timings || !timings.draft_n || timings.draft_n_accepted === undefined) {
    return null;
  }
  const dn = timings.draft_n;
  const da = timings.draft_n_accepted;
  const accPct = Math.round((100 * da) / dn);
  const steps = timings.predicted_n > 0 ? Math.max(1, timings.predicted_n - da) : null;
  const avgLen = steps ? (dn / steps).toFixed(1) : null;
  const stPerSec = steps && timings.predicted_ms > 0
    ? fmtRate((1000 * steps) / timings.predicted_ms)
    : null;
  const histTitle = formatGearHist(histOverride || timings.gear_hist);
  return { accPct, avgLen, stPerSec, histTitle };
}

/**
 * Displays live or completed generation timings (tok/s, token count, prefill,
 * TTFT, elapsed time, speculative draft acceptance, live/avg gear, step rate,
 * and optional D3 chart toggles).
 */
export function MetricsLine({
  timings,
  live = false,
  liveStats = null,
  finishReason = null,
  chartMetric = null,
  onToggleChart = null,
}) {
  if (live) {
    if (timings && timings.predicted_n > 0) {
      const tps = timings.predicted_per_second
        ? fmtRate(timings.predicted_per_second)
        : (timings.predicted_ms > 0 ? fmtRate((1000 * timings.predicted_n) / timings.predicted_ms) : "?");
      const prefill = timings.prompt_n > 0 && timings.prompt_ms > 0
        ? fmtRate((1000 * timings.prompt_n) / timings.prompt_ms)
        : null;
      const spec = specStats(timings, liveStats?.gearHist);

      return (
        <div class="msg-meta">
          <span class="meta-item"><span class="meta-val tps">{tps} t/s</span></span>
          <span class="meta-item"><span class="meta-val">{timings.predicted_n} tok</span></span>
          {liveStats?.liveGear && (
            <span class="meta-item">
              <GearMeter gear={liveStats.liveGear} avgLen={spec?.avgLen} title={spec?.histTitle} />
            </span>
          )}
          {prefill && <span class="meta-item">prefill <span class="meta-val">{prefill} t/s</span></span>}
          {spec && (
            <span class="meta-item" title={spec.histTitle || undefined}>
              draft <span class="meta-val">{spec.accPct}%</span>
              {spec.avgLen && <span class="meta-val">({spec.avgLen})</span>}
            </span>
          )}
          {spec?.stPerSec && <span class="meta-item"><span class="meta-val">{spec.stPerSec} st/s</span></span>}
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
  const spec = specStats(timings);
  const hw = timings.hw_delta || null;
  const hwFlags = [];
  const totalToks = Math.max(1, (timings.prompt_n || 0) + (timings.predicted_n || 0));
  const ssdKbTok = hw?.llama_disk_read_mb ? (hw.llama_disk_read_mb * 1024) / totalToks : 0;
  if (hw?.llama_disk_read_mb >= 40 && (ssdKbTok > 380 || (totalToks < 200 && hw.llama_disk_read_mb >= 80))) {
    hwFlags.push(`SSD +${Math.round(hw.llama_disk_read_mb)}M`);
  }
  if (hw?.thermal_max && hw.thermal_max !== "nominal") hwFlags.push(`therm:${hw.thermal_max}`);
  if (hw?.pressure_max && hw.pressure_max !== "normal") hwFlags.push(`mem:${hw.pressure_max}`);
  const hasCharts = Boolean(onToggleChart && Array.isArray(timings.series) && timings.series.length >= 3);

  const clickProps = (key, title) =>
    hasCharts
      ? {
          class: `meta-item meta-clickable ${chartMetric === key ? "active" : ""}`,
          onClick: () => onToggleChart(key),
          title: `${title} — click for D3 chart`,
        }
      : { class: "meta-item", title };

  return (
    <div class="msg-meta">
      {tps && (
        <span {...clickProps("tps", "Decode throughput")}>
          <span class="meta-val tps">{tps} t/s</span>
        </span>
      )}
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
      {spec && (
        <span {...clickProps("spec", spec.histTitle || "Speculative draft acceptance")}>
          draft <span class="meta-val">{spec.accPct}%</span>
        </span>
      )}
      {spec?.avgLen && (
        <span {...clickProps("gear", spec.histTitle || "Mean draft length per verify step")}>
          <span class="meta-gear">G{spec.avgLen}</span>
        </span>
      )}
      {spec?.stPerSec && (
        <span {...clickProps("steps", "Verify steps per second")}>
          <span class="meta-val">{spec.stPerSec} st/s</span>
        </span>
      )}
      {hwFlags.map((flag) => (
        <span key={flag} class="meta-item" title="Hardware condition observed during this turn">
          <span class="meta-warn">{flag}</span>
        </span>
      ))}
      {hasCharts && (
        <button
          type="button"
          class={`meta-chart-btn ${chartMetric ? "active" : ""}`}
          onClick={() => onToggleChart("all")}
          title={chartMetric ? "Hide telemetry charts" : "Show D3 telemetry charts"}
        >
          charts
        </button>
      )}
      {finishReason === "aborted" && <span class="meta-item"><span class="meta-val">stopped</span></span>}
      {finishReason === "length" && (
        <span class="meta-item" title="Generation stopped at max_tokens or context limit">
          <span class="meta-warn">truncated</span>
        </span>
      )}
    </div>
  );
}
