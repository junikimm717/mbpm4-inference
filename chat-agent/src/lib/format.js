/**
 * Shared formatting helpers for metrics, deployments, and message text.
 */

export function fmtRate(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return "?";
  return n >= 100 ? n.toFixed(0) : n.toFixed(1);
}

export function formatCtx(nCtx) {
  if (!nCtx) return "";
  return nCtx >= 1024 ? `${Math.round(nCtx / 1024)}K` : `${nCtx}`;
}

export function formatDeploymentText(dep) {
  if (!dep) return "No deployments online";
  const name = dep.modelName || dep.modelId || "local model";
  const ctx = formatCtx(dep.nCtx);
  return [name, dep.profileLabel, ctx].filter(Boolean).join(" · ");
}

export function extractPlainText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((p) => p?.type === "text" && p.text)
      .map((p) => p.text)
      .join("\n");
  }
  return "";
}

export function extractImages(content) {
  if (!Array.isArray(content)) return [];
  return content
    .filter((p) => p?.type === "image_url" && p.image_url?.url)
    .map((p) => p.image_url.url);
}
