import { useState, useEffect, useCallback } from "preact/hooks";
import { api } from "./lib/api.js";
import { resolveWorkspace } from "./workspaces/index.js";

/**
 * Top-level shell: discovers active local LLM deployments and mounts whichever
 * workspace matches the active deployment's `ui` tag (with optional manual override).
 */
export function App() {
  const [deployments, setDeployments] = useState([]);
  const [activeUrl, setActiveUrl] = useState(null);
  const [guiError, setGuiError] = useState(false);
  const [workspaceOverride, setWorkspaceOverride] = useState(null);

  const pollHealth = useCallback(async () => {
    try {
      const data = await api.getHealth();
      const online = Array.isArray(data.deployments) ? data.deployments : [];
      setDeployments(online);
      setGuiError(false);
      setActiveUrl((prev) =>
        online.some((d) => d.url === prev) ? prev : (online[0]?.url || null),
      );
    } catch {
      setDeployments([]);
      setActiveUrl(null);
      setGuiError(true);
    }
  }, []);

  useEffect(() => {
    pollHealth();
    const timer = setInterval(pollHealth, 15000);
    const onVis = () => {
      if (!document.hidden) pollHealth();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [pollHealth]);

  const activeDeployment =
    deployments.find((d) => d.url === activeUrl) || deployments[0] || null;

  // Reset manual workspace override when switching deployments.
  function handleSelectDeployment(url) {
    setActiveUrl(url);
    setWorkspaceOverride(null);
  }

  const nativeWorkspace = resolveWorkspace(activeDeployment, null);
  const currentWorkspace = resolveWorkspace(activeDeployment, workspaceOverride);
  const WorkspaceComponent = currentWorkspace.Component;

  useEffect(() => {
    document.title = currentWorkspace.label;
  }, [currentWorkspace.label]);

  return (
    <WorkspaceComponent
      deployment={activeDeployment}
      deployments={deployments}
      guiError={guiError}
      onSelectDeployment={handleSelectDeployment}
      nativeWorkspace={nativeWorkspace}
      onSwitchWorkspace={(id) =>
        setWorkspaceOverride(id === nativeWorkspace.id ? null : id)
      }
    />
  );
}
