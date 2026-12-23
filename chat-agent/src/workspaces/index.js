/**
 * Workspace registry — maps a deployment's `ui` identifier (from `--tags ui=...`)
 * to a self-contained UI component.
 *
 * Adding a new specialized UI (e.g. code review, OCR, audio) only requires:
 *   1. Creating `src/workspaces/<name>/<Name>Workspace.jsx`
 *   2. Registering it in `WORKSPACES` below
 */
import { ChatWorkspace } from "./chat/ChatWorkspace.jsx";
import { TranslateWorkspace } from "./translate/TranslateWorkspace.jsx";

export const WORKSPACES = {
  chat: {
    id: "chat",
    label: "Chat",
    Component: ChatWorkspace,
  },
  translate: {
    id: "translate",
    label: "Translate",
    Component: TranslateWorkspace,
  },
};

export function resolveWorkspace(deployment, overrideId = null) {
  const id = overrideId || deployment?.ui || "chat";
  return WORKSPACES[id] || WORKSPACES.chat;
}
