import type { HealthResponse, ViewKey } from "../types";

interface HeaderProps {
  activeView: ViewKey;
  onChangeView: (view: ViewKey) => void;
  health: HealthResponse | null;
  healthError: boolean;
}

const NAV_ITEMS: { key: ViewKey; label: string }[] = [
  { key: "analyze", label: "Analyze" },
  { key: "evaluation", label: "Evaluation" },
  { key: "length", label: "Length Study" },
  { key: "methodology", label: "Methodology" },
];

export function Header({
  activeView,
  onChangeView,
  health,
  healthError,
}: HeaderProps) {
  const statusLabel = healthError
    ? "API offline"
    : health?.status === "ready"
      ? health.has_transformer
        ? "3 models ready"
        : "2 models ready"
      : "Loading…";

  const dotClass = healthError
    ? "status-dot error"
    : health?.status === "ready"
      ? "status-dot ready"
      : "status-dot";

  return (
    <header className="top-bar">
      <div className="top-bar-inner">
        <button
          type="button"
          className="brand"
          onClick={() => onChangeView("analyze")}
          aria-label="Go to Analyze view"
        >
          <span className="brand-mark" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
              <rect x="1.5" y="6" width="2.2" height="6.5" rx="0.8" fill="currentColor" />
              <rect x="5.9" y="2" width="2.2" height="10.5" rx="0.8" fill="currentColor" />
              <rect x="10.3" y="4.5" width="2.2" height="8" rx="0.8" fill="currentColor" />
            </svg>
          </span>
          <span className="brand-name">Sentiment Workbench</span>
          <span className="brand-divider" />
          <span className="brand-sub">Multi-domain NLP</span>
        </button>

        <nav className="nav-tabs" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              type="button"
              className={`nav-tab ${activeView === item.key ? "active" : ""}`}
              onClick={() => onChangeView(item.key)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="status-pill" title={health?.engine || "Backend status"}>
          <span className={dotClass} />
          <span>{statusLabel}</span>
        </div>
      </div>
    </header>
  );
}
