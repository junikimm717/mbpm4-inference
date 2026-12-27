/**
 * Compact 7-bar speculative gear indicator (G1–G7, or SAM when ngram-sam fires).
 */
export function GearMeter({ gear, avgLen = null, title = null }) {
  const isSam = gear > 7;
  const g = Math.max(1, Math.min(7, Math.round(gear || 1)));
  const lvl = isSam || g >= 5 ? "hi" : g >= 3 ? "mid" : "lo";
  const tip = title || (isSam
    ? `Live ngram-sam match (${gear} drafted tokens${avgLen ? ` · avg G${avgLen}` : ""})`
    : `Live speculative gear G${g} (${g} draft${g > 1 ? "s" : ""} → ${g + 1} tok/step${avgLen ? ` · avg G${avgLen}` : ""})`);

  return (
    <span class={`gear-meter ${lvl}`} title={tip} aria-label={tip}>
      <span class="gear-bars" aria-hidden="true">
        {[1, 2, 3, 4, 5, 6, 7].map((n) => (
          <i key={n} class={`gb b${n} ${isSam || n <= g ? "on" : ""}`} />
        ))}
      </span>
      <b class="gear-lbl">{isSam ? `SAM ${gear}` : `G${g}`}</b>
    </span>
  );
}
