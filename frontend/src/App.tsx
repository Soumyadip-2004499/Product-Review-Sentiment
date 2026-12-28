import { useCallback, useEffect, useState } from "react";
import { AlertCircle, Loader2 } from "lucide-react";
import {
  fetchEvaluation,
  fetchHealth,
  fetchPresets,
  predictSentiment,
} from "./api";
import { AnalyzeView } from "./components/AnalyzeView";
import { EvaluationView } from "./components/EvaluationView";
import { Header } from "./components/Header";
import { LengthStudyView } from "./components/LengthStudyView";
import { MethodologyView } from "./components/MethodologyView";
import type {
  EvaluationResponse,
  HealthResponse,
  HistoryEntry,
  ModelMode,
  PredictResponse,
  PresetReview,
  ViewKey,
} from "./types";

const MAX_HISTORY = 8;

export default function App() {
  const [activeView, setActiveView] = useState<ViewKey>("analyze");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [presets, setPresets] = useState<PresetReview[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [evalLoading, setEvalLoading] = useState(true);
  const [evalError, setEvalError] = useState<string | null>(null);

  // Analyzer state
  const [text, setText] = useState("");
  const [mode, setMode] = useState<ModelMode>("all");
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  useEffect(() => {
    let cancelled = false;

    fetchHealth()
      .then((h) => {
        if (!cancelled) {
          setHealth(h);
          setHealthError(false);
          if (h.has_transformer === false) {
            setMode((prev) => (prev === "all" || prev === "transformer" ? "both" : prev));
          }
        }
      })
      .catch(() => {
        if (!cancelled) setHealthError(true);
      });

    fetchPresets()
      .then((list) => {
        if (!cancelled) setPresets(list);
      })
      .catch(() => {
        /* Handled gracefully by empty preset grid */
      });

    fetchEvaluation()
      .then((ev) => {
        if (!cancelled) {
          setEvaluation(ev);
          setEvalError(null);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setEvalError(err.message);
      })
      .finally(() => {
        if (!cancelled) setEvalLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const handleAnalyze = useCallback(
    async (
      overrideText?: string,
      overrideMode?: ModelMode,
      presetTitle?: string,
    ) => {
      const targetText = (overrideText ?? text).trim();
      const targetMode = overrideMode ?? mode;
      if (!targetText) {
        setError("Please enter a product review before analyzing.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const res = await predictSentiment(targetText, targetMode);
        setResult(res);
        setHealthError(false);
        setHistory((prev) => {
          const entry: HistoryEntry = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            timestamp: new Date().toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            presetTitle,
            result: res,
          };
          const deduped = prev.filter(
            (item) =>
              !(
                item.result.raw_text === res.raw_text &&
                item.result.mode === res.mode
              ),
          );
          return [entry, ...deduped].slice(0, MAX_HISTORY);
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to score review.";
        setError(message);
      } finally {
        setLoading(false);
      }
    },
    [text, mode],
  );

  const handleSelectPreset = useCallback(
    (preset: PresetReview) => {
      setActivePresetId(preset.id);
      setText(preset.text);
      void handleAnalyze(preset.text, mode, preset.title);
    },
    [handleAnalyze, mode],
  );

  const handleInspectReview = useCallback(
    (reviewText: string) => {
      const targetMode: ModelMode = health?.has_transformer ? "all" : "both";
      setActivePresetId(null);
      setText(reviewText);
      setMode(targetMode);
      setActiveView("analyze");
      window.scrollTo({ top: 0, behavior: "smooth" });
      void handleAnalyze(reviewText, targetMode);
    },
    [handleAnalyze, health?.has_transformer],
  );

  const handleClear = useCallback(() => {
    setText("");
    setActivePresetId(null);
    setResult(null);
    setError(null);
  }, []);

  const handleLoadHistory = useCallback((entry: HistoryEntry) => {
    setActivePresetId(null);
    setText(entry.result.raw_text);
    setMode(entry.result.mode);
    setResult(entry.result);
    setError(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const renderEvaluationGate = (content: () => React.ReactNode) => {
    if (evalLoading) {
      return (
        <div className="card loading-state">
          <Loader2
            size={18}
            className="spin"
            style={{ marginBottom: 8, color: "var(--ink-muted)" }}
          />
          <div>Loading live test-set evaluation…</div>
        </div>
      );
    }
    if (evalError || !evaluation) {
      return (
        <div className="card loading-state" style={{ color: "var(--neg-ink)" }}>
          <AlertCircle size={18} style={{ marginBottom: 8 }} />
          <div>
            Could not load evaluation data from <span className="mono">/api/evaluation</span>.{" "}
            {evalError || "Ensure api.py is running."}
          </div>
        </div>
      );
    }
    return content();
  };

  return (
    <div className="app-shell">
      <Header
        activeView={activeView}
        onChangeView={(view) => {
          setActiveView(view);
          window.scrollTo({ top: 0, behavior: "instant" });
        }}
        health={health}
        healthError={healthError}
      />

      <main className="main-content">
        {activeView === "analyze" && (
          <AnalyzeView
            health={health}
            presets={presets}
            text={text}
            onTextChange={(val) => {
              setText(val);
              if (activePresetId) setActivePresetId(null);
              if (error) setError(null);
            }}
            mode={mode}
            onModeChange={setMode}
            activePresetId={activePresetId}
            onSelectPreset={handleSelectPreset}
            onAnalyze={handleAnalyze}
            onClear={handleClear}
            result={result}
            loading={loading}
            error={error}
            history={history}
            onLoadHistory={handleLoadHistory}
            onClearHistory={() => setHistory([])}
          />
        )}

        {activeView === "evaluation" &&
          renderEvaluationGate(() => (
            <EvaluationView
              data={evaluation!}
              onInspectReview={handleInspectReview}
            />
          ))}

        {activeView === "length" &&
          renderEvaluationGate(() => (
            <LengthStudyView
              data={evaluation!}
              onInspectReview={handleInspectReview}
            />
          ))}

        {activeView === "methodology" &&
          renderEvaluationGate(() => <MethodologyView data={evaluation!} />)}
      </main>

      <footer className="app-footer">
        <div className="app-footer-inner">
          <span>
            Product Review Sentiment Analysis · 63k Multi-domain Pool (Polarity + Cleanlab + E-com 10k)
          </span>
          <span className="mono">
            {health?.engine ?? "FastAPI + React"} · Live eval on held-out test splits
          </span>
        </div>
      </footer>
    </div>
  );
}
