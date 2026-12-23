/**
 * Pluggable prompt builders for TranslateWorkspace.
 *
 * Deployments choose a strategy via `--tags prompt_style=<id>` (default: "instruct").
 * Dedicated translation models whose own chat template handles formatting can
 * pass `prompt_style=raw` or add a new entry here without touching UI components.
 */

const DEFAULT_INSTRUCT_SYSTEM =
  "You are a professional translator. Translate the user's text into the requested " +
  "target language accurately and naturally, preserving tone, idioms, and register. " +
  "Output ONLY the translation—no explanations, notes, or surrounding quotes.";

export const PROMPT_BUILDERS = {
  instruct({ text, sourceLabel, targetLabel, systemOverride }) {
    const srcClause = !sourceLabel || sourceLabel === "Auto" ? "" : ` from ${sourceLabel}`;
    return {
      system: systemOverride || DEFAULT_INSTRUCT_SYSTEM,
      messages: [{ role: "user", content: `Translate${srcClause} to ${targetLabel}:\n${text}` }],
    };
  },

  raw({ text, systemOverride }) {
    return {
      system: systemOverride || "",
      messages: [{ role: "user", content: text }],
    };
  },
};

export function buildTranslationRequest(style, params) {
  const builder = PROMPT_BUILDERS[style] || PROMPT_BUILDERS.instruct;
  return builder(params);
}
