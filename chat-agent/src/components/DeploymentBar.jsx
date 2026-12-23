import { formatCtx, formatDeploymentText } from "../lib/format.js";

/**
 * Displays the active deployment metadata under the composer (or switcher pills
 * when multiple local llama-server deployments are online simultaneously).
 */
export function DeploymentBar({ deployments, activeDeployment, onSelect }) {
  if (!activeDeployment) {
    return <div class="composer-model">No deployments online</div>;
  }

  if (deployments.length <= 1) {
    const name = activeDeployment.modelName || activeDeployment.modelId || "local model";
    const details = [activeDeployment.profileLabel, formatCtx(activeDeployment.nCtx)]
      .filter(Boolean)
      .join(" · ");
    return (
      <div class="composer-model">
        <span class="model-tag">{name}</span>
        {details ? ` · ${details}` : ""}
      </div>
    );
  }

  return (
    <div class="composer-model">
      {deployments.map((dep) => (
        <button
          key={dep.url}
          type="button"
          class={`dep-pill${dep.url === activeDeployment.url ? " active" : ""}`}
          onClick={() => onSelect(dep.url)}
        >
          {formatDeploymentText(dep)} ({dep.portLabel})
        </button>
      ))}
    </div>
  );
}
