/**
 * Per-turn speculative decoding telemetry tracker (shared format for server & D3 charts).
 *
 * Records downsampled time-series tuples:
 *   [tSec, tok, tps, stPerSec, specPct, tokPerStep, gear, isThink]
 * plus exact per-step gear histogram (`gear_hist`).
 */
export function createTurnTracker() {
  let prevDraftN = 0;
  let stepCount = 0;
  let curGear = 0;
  const gearHist = {};
  const chartWin = [];
  const rawSeries = [];
  let lastSeriesMs = -1;
  let lastTimings = null;

  function recordPoint(ms, gt, st, dn, da, isThink, forcePt) {
    if (ms <= 0 || gt <= 0) return;
    const last = chartWin[chartWin.length - 1];
    if (!last || ms > last.ms || gt > last.gt) {
      chartWin.push({ ms, gt, st, dn, da });
      while (chartWin.length > 2 && ms - chartWin[1].ms >= 600) {
        chartWin.shift();
      }
    }
    const minGap = ms < 1500 ? 100 : 250;
    if (!forcePt && lastSeriesMs >= 0 && ms - lastSeriesMs < minGap) return;
    if (forcePt && lastSeriesMs >= 0 && Math.abs(ms - lastSeriesMs) < 15) return;

    const base = chartWin[0];
    const dMs = base ? ms - base.ms : 0;
    const dTok = base ? gt - base.gt : 0;
    const dSteps = base ? st - base.st : 0;
    const dDraftN = base ? dn - base.dn : 0;
    const dDraftAcc = base ? da - base.da : 0;

    const useWin = dMs >= 120 && dTok >= 2;
    const effMs = useWin ? dMs : ms;
    const effTok = useWin ? dTok : gt;
    const effSteps = useWin ? dSteps : st;
    const effDraftN = useWin ? dDraftN : dn;
    const effDraftAcc = useWin ? dDraftAcc : da;
    if (effMs <= 0) return;

    const ptTps = +(effTok * 1000 / effMs).toFixed(1);
    const ptStps = effSteps > 0 ? +(effSteps * 1000 / effMs).toFixed(1) : 0;
    const ptSpec = effDraftN > 0
      ? +(100 * effDraftAcc / effDraftN).toFixed(1)
      : (dn > 0 ? +(100 * da / dn).toFixed(1) : 0);
    const ptTst = effSteps > 0 ? +(effTok / effSteps).toFixed(2) : 0;
    const ptGear = effSteps > 0 && effDraftN > 0
      ? +Math.max(1, Math.min(7, effDraftN / effSteps)).toFixed(2)
      : Math.max(1, Math.min(7, curGear || 1));

    rawSeries.push([
      +(ms / 1000).toFixed(2),
      gt + 1,
      ptTps,
      ptStps,
      ptSpec,
      ptTst,
      ptGear,
      isThink ? 1 : 0,
    ]);
    lastSeriesMs = ms;
  }

  function onTimings(t, isThink) {
    if (!t) return;
    lastTimings = t;
    const dn = t.draft_n || 0;
    const da = t.draft_n_accepted || 0;
    if (typeof t.draft_n === "number" && t.draft_n > prevDraftN) {
      const d = t.draft_n - prevDraftN;
      prevDraftN = t.draft_n;
      curGear = d;
      const key = d > 7 ? "sam" : String(d);
      gearHist[key] = (gearHist[key] || 0) + 1;
      stepCount += 1;
    }
    const pn = t.predicted_n || 0;
    const ms = t.predicted_ms || 0;
    const gt = pn > 1 ? pn - 1 : 0;
    const st = stepCount > 0 ? stepCount : (gt > 0 ? (da > 0 ? Math.max(1, gt - da) : gt) : 0);
    recordPoint(ms, gt, st, dn, da, isThink, false);
  }

  function finalize(isThink) {
    if (lastTimings) {
      const ms = lastTimings.predicted_ms || 0;
      const pn = lastTimings.predicted_n || 0;
      const dn = lastTimings.draft_n || 0;
      const da = lastTimings.draft_n_accepted || 0;
      const gt = pn > 1 ? pn - 1 : 0;
      const st = stepCount > 0 ? stepCount : (gt > 0 ? (da > 0 ? Math.max(1, gt - da) : gt) : 0);
      recordPoint(ms, gt, st, dn, da, isThink, true);
    }

    let series = rawSeries;
    if (rawSeries.length > 180) {
      series = [];
      const maxPts = 180;
      const step = (rawSeries.length - 1) / (maxPts - 1);
      for (let i = 0; i < maxPts; i++) {
        series.push(rawSeries[Math.round(i * step)]);
      }
    }

    return {
      series: series.length >= 3 ? series : undefined,
      gear_hist: stepCount > 0 ? { ...gearHist } : undefined,
    };
  }

  function snapshot() {
    return {
      liveGear: curGear || null,
      gearHist: stepCount > 0 ? { ...gearHist } : null,
    };
  }

  return { onTimings, finalize, snapshot };
}
