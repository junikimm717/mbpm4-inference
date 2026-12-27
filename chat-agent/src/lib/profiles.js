/**
 * Per-session reasoning profiles for chat-agent.
 * Each profile bundles thinking enablement and sampling parameters.
 */
export const DEFAULT_REASONING_PROFILE = "thinking";

export const REASONING_PROFILES = {
  thinking: {
    id: "thinking",
    label: "Think",
    detail: "T=1.0",
    title: "Thinking ON · temperature 1.0, top_p 0.95, top_k 20",
    opts: {
      temperature: 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      extra: {
        reasoning_effort: "high",
        chat_template_kwargs: { enable_thinking: true },
      },
    },
  },
  direct: {
    id: "direct",
    label: "Direct",
    detail: "T=0.6",
    title: "Thinking OFF · temperature 0.6, top_p 0.95, top_k 20",
    opts: {
      temperature: 0.6,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      extra: {
        reasoning_effort: "off",
        chat_template_kwargs: { enable_thinking: false },
      },
    },
  },
};

export function normalizeReasoningProfile(id) {
  return id && Object.prototype.hasOwnProperty.call(REASONING_PROFILES, id)
    ? id
    : DEFAULT_REASONING_PROFILE;
}
