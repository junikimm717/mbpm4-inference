# chat-agent

Local web UI for `llama-server` deployments (Preact + Vite frontend, zero-dep Node backend).

## Structure

- `server/`:
  - `index.mjs` — HTTP router & static asset server (`dist/`)
  - `deployments.mjs` — probes upstreams (`/v1/models`, `/props`), parses `--tags` into normalized deployments + `uiConfig`
  - `sessions.mjs` — JSON chat session store (`chat-agent/sessions/`)
  - `proxy.mjs` — OpenAI SSE streaming proxy with abort & rollback handling
- `src/`:
  - `App.jsx` — polls `/api/health` and mounts the active deployment's workspace
  - `workspaces/index.js` — maps `deployment.ui` (`chat`, `translate`, …) to workspace components
  - `workspaces/chat/` — multi-turn chat UI (sessions, temporary chat, system prompt, markdown, vision, reasoning)
  - `workspaces/translate/` — two-pane translation UI driven by `deployment.uiConfig` (`languages`, `promptStyle`)
  - `components/` — shared UI primitives (`DeploymentBar`, `MetricsLine`, `MarkdownView`, `ErrorBanner`, `ImageLightbox`)
  - `lib/` — REST/SSE client (`api.js`), safe markdown (`markdown.js`), formatters (`format.js`)

## Adding a language, model, or new workspace

- **Different languages or model (zero code changes):** set `--tags` on `llama-server`:
  ```bash
  --tags "model=My Model,profile=translate,label=Translate,ui=translate,langs=en|ja|de|fr,no-thinking"
  ```
  Use `langs_strict` to hide the custom language box, or `prompt_style=raw` for dedicated translation models whose own chat template handles formatting.
- **New specialized UI:** create `src/workspaces/<name>/<Name>Workspace.jsx`, register it in `src/workspaces/index.js`, and launch `llama-server` with `--tags ...,ui=<name>`. Any `ui_<key>=<value>` tags pass straight into `deployment.uiConfig`.

## Development

```bash
npm --prefix chat-agent install
npm --prefix chat-agent run build   # production bundle -> dist/
npm --prefix chat-agent run dev     # Vite HMR on :5173 (proxies /api -> :8180)
./scripts/gui.sh                    # auto-builds if needed and serves on :8180
```
