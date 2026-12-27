import { useEffect, useState } from "preact/hooks";
import { api } from "../lib/api.js";

/**
 * Compact header readout for M4 Pro GPU util, llama-server RSS, thermal state,
 * memory pressure, and active SSD page-ins. Quiet when healthy; highlights in
 * amber/red only when hardware pressure or throttling is detected.
 */
export function HwStatus({ streaming = false }) {
  const [snap, setSnap] = useState(null);

  useEffect(() => {
    let alive = true;
    const poll = () => {
      if (document.visibilityState === "hidden") return;
      api.getTelemetry()
        .then((data) => {
          if (alive && data && data.ts) setSnap(data);
        })
        .catch(() => {});
    };
    poll();
    const id = setInterval(poll, streaming ? 1500 : 3000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [streaming]);

  if (!snap) return null;

  const gpuPct = snap.gpu?.util_pct;
  const rssGb = snap.llama?.rss_gb ?? snap.gpu?.in_use_gb;
  const thermal = snap.thermal && snap.thermal !== "unknown" ? snap.thermal : null;
  const pressure = snap.mem?.pressure;
  const swapMb = snap.mem?.swap_used_mb;
  const ssdMbS = snap.llama?.disk_read_mb_s;

  const alerts = [];
  if (thermal && thermal !== "nominal") alerts.push(`therm:${thermal}`);
  if (pressure && pressure !== "normal") alerts.push(`mem:${pressure}`);
  if (typeof ssdMbS === "number" && ssdMbS >= 20) alerts.push(`SSD ${ssdMbS.toFixed(0)}MB/s`);

  const severity =
    thermal === "serious" || thermal === "critical" || pressure === "critical"
      ? "err"
      : alerts.length > 0
        ? "warn"
        : "";

  const tipParts = [];
  if (typeof gpuPct === "number") tipParts.push(`GPU ${gpuPct}%`);
  if (typeof snap.llama?.rss_gb === "number") tipParts.push(`llama RSS ${snap.llama.rss_gb.toFixed(1)} GiB`);
  if (typeof snap.mem?.wired_gb === "number") tipParts.push(`wired ${snap.mem.wired_gb.toFixed(1)} GiB`);
  if (typeof swapMb === "number") tipParts.push(`swap ${swapMb >= 1024 ? `${(swapMb / 1024).toFixed(1)}G` : `${Math.round(swapMb)}M`}`);
  if (thermal) tipParts.push(`thermal: ${thermal}`);
  if (pressure) tipParts.push(`mem pressure: ${pressure}`);
  if (typeof snap.llama?.disk_read_mb === "number") tipParts.push(`llama SSD read: ${snap.llama.disk_read_mb.toFixed(0)} MB`);

  return (
    <span class={`hw-pill ${severity}`} title={tipParts.join(" · ")}>
      {typeof gpuPct === "number" && <span>GPU {gpuPct}%</span>}
      {typeof rssGb === "number" && <span>{rssGb.toFixed(1)}G</span>}
      {alerts.map((a) => (
        <span key={a} class="hw-alert">{a}</span>
      ))}
    </span>
  );
}
