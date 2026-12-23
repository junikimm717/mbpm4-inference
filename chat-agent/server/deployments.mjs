/**
 * Upstream llama-server discovery and structured tag/capability parsing.
 *
 * Deployments advertise their identity, UI workspace, and mode config via
 * llama-server `--tags`, e.g.:
 *   --tags "model=Qwen4 35B-A3B,profile=translate,label=Translate,ui=translate,langs=en|ko|es,no-thinking"
 *
 * Unknown `ui_*` tags pass through into `uiConfig` untouched so new workspaces
 * can introduce parameters without modifying this file.
 */

const COMMON_LANG_NAMES = {
  auto: "Auto",
  en: "English",
  ko: "Korean",
  es: "Spanish",
  ja: "Japanese",
  zh: "Chinese",
  fr: "French",
  de: "German",
  pt: "Portuguese",
  it: "Italian",
  ru: "Russian",
  ar: "Arabic",
  hi: "Hindi",
  vi: "Vietnamese",
  th: "Thai",
  nl: "Dutch",
  pl: "Polish",
  tr: "Turkish",
  uk: "Ukrainian",
  id: "Indonesian",
};

const DEFAULT_TRANSLATE_LANGS = "en|ko|es";

export function parseUpstreams(env = process.env) {
  const raw = env.GUI_UPSTREAMS
    ? env.GUI_UPSTREAMS.split(",").map((s) => s.trim()).filter(Boolean)
    : env.GUI_UPSTREAM
      ? [env.GUI_UPSTREAM.trim()]
      : ["http://127.0.0.1:8080/v1", "http://127.0.0.1:8081/v1"];
  return raw.map((u) => u.replace(/\/+$/, ""));
}

export function parseTags(rawTags) {
  const meta = {};
  const flags = new Set();
  for (const entry of Array.isArray(rawTags) ? rawTags : []) {
    const s = String(entry || "").trim();
    if (!s) continue;
    const eq = s.indexOf("=");
    if (eq > 0) {
      meta[s.slice(0, eq).trim().toLowerCase()] = s.slice(eq + 1).trim();
    } else {
      flags.add(s.toLowerCase());
    }
  }
  return { meta, flags };
}

/**
 * Parses `langs=en|ko|es` or `langs=en:English|ja:日本語|any` into normalized
 * language descriptors: `{ code, label, short }`.
 */
export function parseLanguages(spec) {
  const raw = (spec || DEFAULT_TRANSLATE_LANGS).trim();
  const tokens = raw.split(/[|;]/).map((s) => s.trim()).filter(Boolean);
  let allowCustom = false;
  const languages = [];

  for (const tok of tokens) {
    if (tok.toLowerCase() === "any" || tok === "*") {
      allowCustom = true;
      continue;
    }
    const colon = tok.indexOf(":");
    const code = (colon > 0 ? tok.slice(0, colon) : tok).trim();
    if (!code) continue;
    const lower = code.toLowerCase();
    const label = colon > 0
      ? tok.slice(colon + 1).trim()
      : (COMMON_LANG_NAMES[lower] || code);
    const short = code.length <= 4 ? code.toUpperCase() : label.slice(0, 3).toUpperCase();
    languages.push({ code: lower, label, short });
  }

  return { languages, allowCustom };
}

function buildUiConfig(ui, meta, flags) {
  const config = {};

  // Forward any `ui_<key>=<val>` tags directly for future workspaces.
  for (const [k, v] of Object.entries(meta)) {
    if (k.startsWith("ui_")) {
      config[k.slice(3)] = v;
    }
  }

  if (ui === "translate") {
    const { languages, allowCustom } = parseLanguages(meta.langs);
    config.languages = languages;
    // Allow custom typed target language by default unless explicitly locked (`langs_strict`).
    config.allowCustomLanguage = allowCustom || !flags.has("langs_strict");
    // "instruct" wraps text with a clean translator prompt; "raw" sends user text verbatim
    // (for dedicated translation models whose own chat template handles the task).
    config.promptStyle = (meta.prompt_style || "instruct").toLowerCase();
  }

  return config;
}

export async function probeUpstream(baseUrl, fallbackModel) {
  let portLabel = baseUrl;
  try {
    const u = new URL(baseUrl);
    portLabel = `:${u.port || (u.protocol === "https:" ? 443 : 80)}`;
  } catch { /* fallback */ }

  try {
    const res = await fetch(`${baseUrl}/models`, { signal: AbortSignal.timeout(1500) });
    if (!res.ok) return { ok: false, url: baseUrl, portLabel, error: `HTTP ${res.status}` };
    const data = await res.json();
    const m0 = data.data?.[0] || {};
    const aliases = Array.isArray(m0.aliases) && m0.aliases.length
      ? m0.aliases
      : (m0.id ? [m0.id] : []);
    const tags = Array.isArray(m0.tags) ? m0.tags.filter(Boolean) : [];
    const { meta, flags } = parseTags(tags);

    let nCtx = m0.meta?.n_ctx || null;
    let vision = false;
    let reasoning = true;
    let temp = null;

    try {
      const propsUrl = `${baseUrl.replace(/\/v1$/, "")}/props`;
      const pr = await fetch(propsUrl, { signal: AbortSignal.timeout(1000) });
      if (pr.ok) {
        const props = await pr.json();
        vision = Boolean(props?.modalities?.vision);
        if (!nCtx && props?.default_generation_settings?.n_ctx) {
          nCtx = props.default_generation_settings.n_ctx;
        }
        if (props?.default_generation_settings?.params?.temperature !== undefined) {
          temp = props.default_generation_settings.params.temperature;
        }
        if (props?.chat_template_caps?.supports_reasoning_effort === false) {
          reasoning = false;
        }
      }
    } catch { /* non-llama.cpp upstream */ }

    const modelId = aliases[0] || m0.id || fallbackModel;
    const modelName = meta.model || modelId;
    const profile = (meta.profile || "general").toLowerCase();
    const profileLabel = meta.label
      || (meta.profile ? meta.profile[0].toUpperCase() + meta.profile.slice(1) : null);

    // Explicit `ui=<id>` wins; otherwise fall back to `translate` if profile is translate, else `chat`.
    const ui = (meta.ui || (profile === "translate" ? "translate" : "chat")).toLowerCase();

    if (flags.has("no-thinking") || meta.thinking === "false") reasoning = false;
    else if (flags.has("thinking") || meta.thinking === "true") reasoning = true;

    const uiConfig = buildUiConfig(ui, meta, flags);

    return {
      ok: true,
      url: baseUrl,
      portLabel,
      models: data.data?.length || 1,
      modelId,
      modelName,
      aliases,
      tags,
      profile,
      profileLabel,
      ui,
      uiConfig,
      capabilities: { vision, reasoning },
      // Top-level aliases kept for backwards-compatible /api/health consumers.
      vision,
      reasoning,
      nCtx,
      temp,
    };
  } catch (e) {
    return { ok: false, url: baseUrl, portLabel, error: e.message };
  }
}

export async function probeAllUpstreams(upstreams, fallbackModel) {
  const results = await Promise.all(upstreams.map((u) => probeUpstream(u, fallbackModel)));
  const online = results.filter((d) => d.ok);
  const primary = online[0] || results[0];
  return {
    ok: online.length > 0,
    deployments: online,
    configured: upstreams,
    upstream: primary?.url || upstreams[0],
    models: primary?.models || 0,
    vision: Boolean(primary?.vision),
    reasoning: Boolean(primary?.reasoning),
    modelId: primary?.modelId || null,
    modelName: primary?.modelName || null,
    aliases: primary?.aliases || [],
    tags: primary?.tags || [],
    profile: primary?.profile || null,
    profileLabel: primary?.profileLabel || null,
    ui: primary?.ui || "chat",
    uiConfig: primary?.uiConfig || {},
    nCtx: primary?.nCtx || null,
    temp: primary?.temp ?? null,
  };
}
