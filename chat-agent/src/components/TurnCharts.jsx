import { useEffect, useRef, useState } from "preact/hooks";

/**
 * Synchronized per-turn D3 telemetry charts (ported from frame16-inference/framechat):
 *   - 5 metrics: tok/s, st/s, spec %, gear (G1-G7), tok/step
 *   - All (2x2) or single-metric expanded view
 *   - Shaded THINK phase bands, dashed turn-average reference line,
 *     synchronized hover/drag crosshair + readout, and time/tokens X-axis toggle.
 */
export const CHART_METRICS = [
  {
    key: "tps",
    label: "tok/s",
    idx: 2,
    color: "var(--chart-tps)",
    fmt: (v) => `${v.toFixed(1)} tok/s`,
    short: (v) => v.toFixed(0),
    avgFn: (t) => (t?.predicted_n > 0 && t?.predicted_ms > 0 ? (1000 * t.predicted_n) / t.predicted_ms : null),
  },
  {
    key: "steps",
    label: "st/s",
    idx: 3,
    color: "var(--chart-steps)",
    fmt: (v) => `${v.toFixed(1)} st/s`,
    short: (v) => v.toFixed(0),
    avgFn: (t) => {
      if (!t || !(t.predicted_n > 0) || !(t.predicted_ms > 0)) return null;
      const steps = Math.max(1, t.predicted_n - (t.draft_n_accepted || 0));
      return (1000 * steps) / t.predicted_ms;
    },
  },
  {
    key: "spec",
    label: "spec %",
    idx: 4,
    color: "var(--chart-spec)",
    fmt: (v) => `${v.toFixed(0)}%`,
    short: (v) => `${v.toFixed(0)}%`,
    domain: [0, 100],
    avgFn: (t) => (t?.draft_n > 0 ? (100 * (t.draft_n_accepted || 0)) / t.draft_n : null),
  },
  {
    key: "gear",
    label: "draft len",
    idx: 6,
    color: "var(--chart-gear)",
    fmt: (v) => (v > 7.05 ? `SAM ${v.toFixed(1)}` : `G${v.toFixed(1)}`),
    short: (v) => (v > 7 ? `${Math.round(v)}` : `G${v.toFixed(0)}`),
    avgFn: (t) => {
      if (!t?.draft_n || !(t.predicted_n > 0)) return null;
      const steps = Math.max(1, t.predicted_n - (t.draft_n_accepted || 0));
      return Math.max(1, t.draft_n / steps);
    },
  },
  {
    key: "tst",
    label: "tok/step",
    idx: 5,
    color: "var(--chart-tst)",
    fmt: (v) => `${v.toFixed(2)} t/st`,
    short: (v) => v.toFixed(1),
    avgFn: (t) => {
      if (!t || !(t.predicted_n > 0)) return null;
      const steps = Math.max(1, t.predicted_n - (t.draft_n_accepted || 0));
      return t.predicted_n / steps;
    },
  },
];

function D3MetricPlot({ series, metric, xMode, timings, height, hoverIdx, onHover }) {
  const hostRef = useRef(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const update = () => {
      const w = Math.floor(el.getBoundingClientRect().width);
      if (w > 0) setWidth(w);
    };
    update();
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(update);
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  useEffect(() => {
    const el = hostRef.current;
    const d3 = window.d3;
    if (!el || !d3 || !series?.length || width < 60) return;

    const m = { top: 14, right: 14, bottom: 22, left: 40 };
    const iw = Math.max(40, width - m.left - m.right);
    const ih = Math.max(40, height - m.top - m.bottom);
    const xIdx = xMode === "tok" ? 1 : 0;
    const yIdx = metric.idx;

    const xExtent = d3.extent(series, (d) => d[xIdx]);
    const xMin = xExtent[0] ?? 0;
    const xMax = xExtent[1] > xMin ? xExtent[1] : xMin + 1;

    let yDomain;
    let explicitTicks = metric.ticks || null;
    const isGear = metric.key === "gear";
    const gearHasSam = isGear && (d3.max(series, (d) => d[yIdx]) || 1) > 7.05;
    if (isGear) {
      if (gearHasSam) {
        const yMax = d3.max(series, (d) => d[yIdx]) || 8;
        yDomain = [1, Math.max(8, yMax * 1.12)];
      } else {
        yDomain = [1, 7];
        explicitTicks = [1, 2, 3, 4, 5, 6, 7];
      }
    } else if (metric.domain) {
      yDomain = metric.domain;
    } else {
      const yMax = d3.max(series, (d) => d[yIdx]) || 1;
      yDomain = [0, Math.max(1, yMax * 1.14)];
    }

    const xScale = d3.scaleLinear().domain([xMin, xMax]).range([0, iw]);
    const yScale = d3.scaleLinear().domain(yDomain).range([ih, 0]);
    if (!explicitTicks && !metric.domain) yScale.nice(4);

    const root = d3.select(el);
    root.selectAll("*").remove();

    const gradId = `cg-${metric.key}-${Math.random().toString(36).slice(2, 8)}`;
    const svg = root
      .append("svg")
      .attr("width", width)
      .attr("height", height)
      .attr("class", "d3-svg")
      .attr("role", "img")
      .attr("aria-label", `${metric.label} over turn`);

    const defs = svg.append("defs");
    const grad = defs
      .append("linearGradient")
      .attr("id", gradId)
      .attr("x1", "0%")
      .attr("y1", "0%")
      .attr("x2", "0%")
      .attr("y2", "100%");
    grad.append("stop").attr("offset", "0%").style("stop-color", metric.color).attr("stop-opacity", 0.26);
    grad.append("stop").attr("offset", "100%").style("stop-color", metric.color).attr("stop-opacity", 0.02);

    const g = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);

    // Shaded Think phase bands when turn includes reasoning
    const hasThink = series.some((d) => d[7] === 1);
    const hasWrite = series.some((d) => d[7] === 0);
    if (hasThink) {
      const spans = [];
      let start = null;
      for (let i = 0; i < series.length; i++) {
        if (series[i][7] === 1 && start == null) start = series[i][xIdx];
        if (series[i][7] === 0 && start != null) {
          spans.push([start, series[i][xIdx]]);
          start = null;
        }
      }
      if (start != null) spans.push([start, series[series.length - 1][xIdx]]);
      for (const [s0, s1] of spans) {
        const rx = xScale(s0);
        const rw = Math.max(2, xScale(s1) - rx);
        g.append("rect")
          .attr("class", "d3-think-band")
          .attr("x", rx)
          .attr("y", 0)
          .attr("width", rw)
          .attr("height", ih);
        if (hasWrite && rw >= 34) {
          g.append("text")
            .attr("class", "d3-phase-lbl")
            .attr("x", rx + 4)
            .attr("y", 10)
            .text("THINK");
        }
      }
    }

    // Gridlines
    const yTicks = explicitTicks || yScale.ticks(height >= 140 ? 4 : 3);
    g.append("g")
      .attr("class", "d3-grid")
      .selectAll("line")
      .data(yTicks)
      .join("line")
      .attr("x1", 0)
      .attr("x2", iw)
      .attr("y1", (d) => yScale(d))
      .attr("y2", (d) => yScale(d));

    // Area + Line
    const areaGen = d3
      .area()
      .x((d) => xScale(d[xIdx]))
      .y0(ih)
      .y1((d) => yScale(d[yIdx]))
      .curve(d3.curveMonotoneX);

    const lineGen = d3
      .line()
      .x((d) => xScale(d[xIdx]))
      .y((d) => yScale(d[yIdx]))
      .curve(d3.curveMonotoneX);

    g.append("path").datum(series).attr("fill", `url(#${gradId})`).attr("d", areaGen);

    g.append("path")
      .datum(series)
      .attr("fill", "none")
      .attr("stroke", metric.color)
      .attr("stroke-width", 1.8)
      .attr("stroke-linejoin", "round")
      .attr("stroke-linecap", "round")
      .attr("d", lineGen);

    // MTP max-gear (G7) ceiling reference when SAM bursts push draft length > 7
    if (gearHasSam && yScale.domain()[1] >= 7) {
      const g7y = yScale(7);
      g.append("line")
        .attr("class", "d3-avg-line")
        .attr("x1", 0)
        .attr("x2", iw)
        .attr("y1", g7y)
        .attr("y2", g7y)
        .attr("stroke", "var(--text-dim)");
      g.append("text")
        .attr("class", "d3-avg-lbl")
        .attr("x", 3)
        .attr("y", g7y > 13 ? g7y - 3 : g7y + 10)
        .attr("fill", "var(--text-dim)")
        .text("MTP max (G7) · above = SAM");
    }

    // Dashed turn-average reference line
    const avgVal = metric.avgFn ? metric.avgFn(timings) : null;
    if (avgVal != null && Number.isFinite(avgVal) && avgVal >= yScale.domain()[0] && avgVal <= yScale.domain()[1]) {
      const ay = yScale(avgVal);
      g.append("line")
        .attr("class", "d3-avg-line")
        .attr("x1", 0)
        .attr("x2", iw)
        .attr("y1", ay)
        .attr("y2", ay)
        .attr("stroke", metric.color);
      g.append("text")
        .attr("class", "d3-avg-lbl")
        .attr("x", iw - 2)
        .attr("y", ay > 13 ? ay - 3 : ay + 10)
        .attr("text-anchor", "end")
        .attr("fill", metric.color)
        .text(`avg ${metric.fmt(avgVal)}`);
    }

    // Axes
    const xAxis = d3
      .axisBottom(xScale)
      .ticks(Math.max(3, Math.min(7, Math.floor(iw / 72))))
      .tickSizeOuter(0)
      .tickFormat((v) => (xMode === "tok" ? `${Math.round(v)}t` : `${v >= 10 ? v.toFixed(0) : v.toFixed(1)}s`));
    const yAxis = d3.axisLeft(yScale).tickValues(yTicks).tickSizeOuter(0).tickFormat(metric.short);

    g.append("g").attr("class", "d3-axis").attr("transform", `translate(0,${ih})`).call(xAxis);
    g.append("g").attr("class", "d3-axis").call(yAxis);

    // Synchronized crosshair + dot
    const crossLine = g
      .append("line")
      .attr("class", "d3-cross")
      .attr("y1", 0)
      .attr("y2", ih)
      .style("display", "none");

    const crossDot = g
      .append("circle")
      .attr("class", "d3-dot")
      .attr("r", 3.5)
      .attr("fill", metric.color)
      .style("display", "none");

    el._updateCrosshair = (idx) => {
      if (idx == null || idx < 0 || idx >= series.length) {
        crossLine.style("display", "none");
        crossDot.style("display", "none");
        return;
      }
      const pt = series[idx];
      const cx = xScale(pt[xIdx]);
      const cy = yScale(pt[yIdx]);
      crossLine.attr("x1", cx).attr("x2", cx).style("display", null);
      crossDot.attr("cx", cx).attr("cy", cy).style("display", null);
    };
    el._updateCrosshair(hoverIdx);

    const bisect = d3.bisector((d) => d[xIdx]).center;
    const handlePointer = (event) => {
      const [px] = d3.pointer(event, g.node());
      const xVal = xScale.invert(Math.max(0, Math.min(iw, px)));
      const idx = Math.max(0, Math.min(series.length - 1, bisect(series, xVal)));
      onHover(idx);
    };

    g.append("rect")
      .attr("class", "d3-overlay")
      .attr("width", iw)
      .attr("height", ih)
      .on("pointermove", handlePointer)
      .on("pointerdown", handlePointer)
      .on("pointerleave", () => onHover(null));
  }, [series, metric.key, xMode, width, height, timings]);

  useEffect(() => {
    const el = hostRef.current;
    if (el && el._updateCrosshair) el._updateCrosshair(hoverIdx);
  }, [hoverIdx]);

  return <div class="d3-plot-host" ref={hostRef} style={{ minHeight: `${height}px` }} />;
}

export function TurnCharts({ timings, activeMetric, onSelectMetric, onClose }) {
  const [xMode, setXMode] = useState("time");
  const [hoverIdx, setHoverIdx] = useState(null);
  const panelRef = useRef(null);
  const series = timings?.series;
  const isAll = activeMetric === "all";

  useEffect(() => {
    if (!series || series.length < 3) return;
    let r1 = 0;
    let r2 = 0;
    r1 = requestAnimationFrame(() => {
      r2 = requestAnimationFrame(() => {
        panelRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
    return () => {
      cancelAnimationFrame(r1);
      cancelAnimationFrame(r2);
    };
  }, [isAll]);

  if (!series || series.length < 3) return null;

  const visibleMetrics = isAll
    ? CHART_METRICS.slice(0, 4) // tok/s, st/s, spec %, gear
    : [CHART_METRICS.find((m) => m.key === activeMetric) || CHART_METRICS[0]];

  const pt = hoverIdx != null ? series[hoverIdx] : null;
  const singleM = !isAll ? visibleMetrics[0] : null;
  const singleVals = singleM ? series.map((d) => d[singleM.idx]) : null;
  const sMin = singleVals ? Math.min(...singleVals) : 0;
  const sMax = singleVals ? Math.max(...singleVals) : 0;
  const sAvg = singleM ? singleM.avgFn(timings) : null;

  return (
    <div class="charts-panel" ref={panelRef}>
      <div class="charts-head">
        <div class="charts-tabs" role="tablist" aria-label="Telemetry metric">
          <button type="button" class={`ctab ${isAll ? "on" : ""}`} onClick={() => onSelectMetric("all")}>
            All
          </button>
          {CHART_METRICS.map((m) => (
            <button
              key={m.key}
              type="button"
              class={`ctab ${activeMetric === m.key ? "on" : ""}`}
              style={activeMetric === m.key ? { "--ctab-c": m.color } : undefined}
              onClick={() => onSelectMetric(m.key)}
            >
              {m.label}
            </button>
          ))}
        </div>
        <div class="charts-ctrls">
          <button
            type="button"
            class="ctab-mini"
            title="Toggle X-axis between elapsed seconds and token index"
            onClick={() => setXMode((x) => (x === "time" ? "tok" : "time"))}
          >
            x: {xMode === "time" ? "time" : "tokens"}
          </button>
          <button type="button" class="ctab-close" title="Close charts" aria-label="Close charts" onClick={onClose}>
            ×
          </button>
        </div>
      </div>

      <div class="charts-readout">
        {pt ? (
          <>
            <span class="cr-pos">
              <b>{pt[0].toFixed(1)}s</b> · {pt[1]} tok
              {pt[7] === 1 ? <em class="cr-think">Think</em> : <em class="cr-write">Write</em>}
            </span>
            <span style={{ color: "var(--chart-tps)" }}><b>{pt[2].toFixed(1)}</b> tok/s</span>
            <span style={{ color: "var(--chart-steps)" }}><b>{pt[3].toFixed(1)}</b> st/s</span>
            <span style={{ color: "var(--chart-spec)" }}><b>{pt[4].toFixed(0)}%</b> spec</span>
            <span style={{ color: "var(--chart-gear)" }}>
              <b>{pt[6] > 7.05 ? `SAM ${pt[6].toFixed(1)}` : `G${pt[6].toFixed(1)}`}</b>
            </span>
            <span style={{ color: "var(--chart-tst)" }}><b>{pt[5].toFixed(2)}</b> t/st</span>
          </>
        ) : singleM ? (
          <>
            <span>min <b>{singleM.fmt(sMin)}</b></span>
            {sAvg != null && <span>· avg <b>{singleM.fmt(sAvg)}</b></span>}
            <span>· max <b>{singleM.fmt(sMax)}</b></span>
            <span class="cr-hint">· hover or drag to inspect</span>
          </>
        ) : (
          <span class="cr-hint">
            Synchronized turn telemetry ({series.length} samples · hover or drag any chart)
          </span>
        )}
      </div>

      <div class={`charts-grid ${isAll ? "multi" : "single"}`}>
        {visibleMetrics.map((m) => (
          <div class="chart-card" key={m.key}>
            {isAll && (
              <div class="chart-card-head">
                <button
                  type="button"
                  class="chart-card-title"
                  onClick={() => onSelectMetric(m.key)}
                  title={`Expand ${m.label}`}
                >
                  <i class="cc-dot" style={{ background: m.color }} />
                  <span>{m.label}</span>
                </button>
                <span class="chart-card-val" style={{ color: m.color }}>
                  {pt ? m.fmt(pt[m.idx]) : (() => {
                    const av = m.avgFn(timings);
                    return av != null ? `avg ${m.fmt(av)}` : "";
                  })()}
                </span>
              </div>
            )}
            <D3MetricPlot
              series={series}
              metric={m}
              xMode={xMode}
              timings={timings}
              height={isAll ? 108 : 172}
              hoverIdx={hoverIdx}
              onHover={setHoverIdx}
            />
          </div>
        ))}
      </div>
    </div>
  );
}
