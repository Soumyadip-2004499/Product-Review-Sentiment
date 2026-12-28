import { useMemo, useState, type KeyboardEvent } from "react";
import {
  AlertCircle,
  ArrowRight,
  Check,
  Loader2,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import type {
  BaselinePrediction,
  HealthResponse,
  HistoryEntry,
  LstmPrediction,
  ModelMode,
  PredictResponse,
  PresetReview,
  TransformerPrediction,
} from "../types";

interface AnalyzeViewProps {
  health: HealthResponse | null;
  presets: PresetReview[];
  text: string;
  onTextChange: (val: string) => void;
  mode: ModelMode;
  onModeChange: (mode: ModelMode) => void;
  activePresetId: string | null;
  onSelectPreset: (preset: PresetReview) => void;
  onAnalyze: (overrideText?: string, overrideMode?: ModelMode, presetTitle?: string) => void;
  onClear: () => void;
  result: PredictResponse | null;
  loading: boolean;
  error: string | null;
  history: HistoryEntry[];
  onLoadHistory: (entry: HistoryEntry) => void;
  onClearHistory: () => void;
}

type InspectTab = "nli" | "tokens" | "features" | "cleaned";
type PresetFilter = "all" | "positive" | "negative" | "mixed";

const ALL_MODEL_OPTIONS: {
  key: ModelMode;
  label: string;
  desc: string;
  dot?: "nli" | "lstm" | "base";
}[] = [
  {
    key: "all",
    label: "Compare All",
    desc: "3 engines side by side",
  },
  {
    key: "transformer",
    label: "DeBERTa NLI",
    desc: "Zero-shot reasoning",
    dot: "nli",
  },
  {
    key: "lstm",
    label: "LSTM Model",
    desc: "63k sequence model",
    dot: "lstm",
  },
  {
    key: "baseline",
    label: "TF-IDF + LR",
    desc: "63k n-gram baseline",
    dot: "base",
  },
];

function VerdictCard({
  kind,
  data,
}: {
  kind: "lstm" | "baseline" | "transformer";
  data: LstmPrediction | BaselinePrediction | TransformerPrediction;
}) {
  const isPos = data.label === "positive";
  const pct = Math.max(0, Math.min(100, data.score * 100));
  const dotClass =
    kind === "transformer"
      ? "dot-nli"
      : kind === "lstm"
        ? "dot-lstm"
        : "dot-base";
  const nliData = kind === "transformer" ? (data as TransformerPrediction) : null;

  return (
    <div className={`verdict-box ${data.label}`}>
      <div className="verdict-head">
        <div>
          <div className="verdict-model-label">
            <span className={dotClass} />
            <span>{data.model_name}</span>
          </div>
          <p className="verdict-word">{isPos ? "Positive" : "Negative"}</p>
        </div>
        <div className="verdict-score-col">
          <div className="verdict-conf-num">{(data.confidence * 100).toFixed(1)}%</div>
          <div className="verdict-conf-label">confidence</div>
        </div>
      </div>

      <div className="meter-wrap">
        <div className="meter-track" aria-label={`Raw score ${data.score.toFixed(4)}`}>
          <div
            className={`meter-fill ${data.label}`}
            style={{ width: `${pct}%` }}
          />
          <div className="meter-threshold" title="Decision boundary (0.50)" />
          <div
            className="meter-marker"
            style={{ left: `${pct}%` }}
            title={`p = ${data.score.toFixed(4)}`}
          />
        </div>
        <div className="meter-scale">
          <span>0.00 neg</span>
          <span>0.50</span>
          <span>1.00 pos</span>
        </div>
      </div>

      {nliData?.nuance_note && (
        <div className="verdict-nuance">{nliData.nuance_note}</div>
      )}

      <div className="verdict-foot">
        <span className="mono">
          {kind === "transformer"
            ? `NLI p = ${data.score.toFixed(4)}`
            : kind === "lstm"
              ? `sigmoid = ${data.score.toFixed(4)}`
              : `P(pos) = ${data.score.toFixed(4)}`}
        </span>
        <span className="mono">
          {kind === "transformer" && nliData
            ? `praise ${(nliData.entail_praise * 100).toFixed(0)}% · crit ${(nliData.entail_criticize * 100).toFixed(0)}% · ${nliData.latency_ms.toFixed(0)} ms`
            : kind === "lstm"
              ? `${(data as LstmPrediction).oov_count} OOV · ${(data as LstmPrediction).latency_ms.toFixed(1)} ms`
              : `${(data as BaselinePrediction).active_features} terms · ${(data as BaselinePrediction).latency_ms.toFixed(1)} ms`}
        </span>
      </div>
    </div>
  );
}

export function AnalyzeView({
  health,
  presets,
  text,
  onTextChange,
  mode,
  onModeChange,
  activePresetId,
  onSelectPreset,
  onAnalyze,
  onClear,
  result,
  loading,
  error,
  history,
  onLoadHistory,
  onClearHistory,
}: AnalyzeViewProps) {
  const [presetFilter, setPresetFilter] = useState<PresetFilter>("all");
  const [inspectTab, setInspectTab] = useState<InspectTab>("nli");

  const hasTransformer = health?.has_transformer !== false;
  const modelOptions = useMemo(() => {
    if (hasTransformer) return ALL_MODEL_OPTIONS;
    return ALL_MODEL_OPTIONS.filter((o) => o.key !== "transformer").map((o) =>
      o.key === "all"
        ? { ...o, key: "both" as ModelMode, label: "Compare Both", desc: "LSTM & baseline side by side" }
        : o,
    );
  }, [hasTransformer]);

  const shortMax = health?.length_boundaries.short_max ?? 11;
  const mediumMax = health?.length_boundaries.medium_max ?? 22;

  const liveWordCount = useMemo(() => {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }, [text]);

  const liveLengthGroup = useMemo(() => {
    if (liveWordCount === 0) return null;
    if (liveWordCount <= shortMax) return "Short";
    if (liveWordCount <= mediumMax) return "Medium";
    return "Long";
  }, [liveWordCount, shortMax, mediumMax]);

  const filteredPresets = useMemo(() => {
    if (presetFilter === "all") return presets;
    return presets.filter((p) => p.category === presetFilter);
  }, [presets, presetFilter]);

  const effectiveInspectTab: InspectTab = useMemo(() => {
    if (!result) return "nli";
    if (inspectTab === "nli" && !result.transformer) {
      if (result.lstm) return "tokens";
      if (result.baseline) return "features";
      return "cleaned";
    }
    if (inspectTab === "tokens" && !result.lstm) {
      if (result.transformer) return "nli";
      return result.baseline ? "features" : "cleaned";
    }
    if (inspectTab === "features" && !result.baseline) {
      if (result.transformer) return "nli";
      return result.lstm ? "tokens" : "cleaned";
    }
    return inspectTab;
  }, [result, inspectTab]);

  const maxFeatureAbs = useMemo(() => {
    const feats = result?.baseline?.top_features ?? [];
    return feats.reduce((acc, f) => Math.max(acc, Math.abs(f.contribution)), 0.05);
  }, [result]);

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (text.trim() && !loading) onAnalyze();
    }
  };

  const activeVerdicts = useMemo(() => {
    if (!result) return [];
    const list: { key: string; short: string; label: string; score: number }[] = [];
    if (result.transformer) {
      list.push({
        key: "nli",
        short: "NLI",
        label: result.transformer.label,
        score: result.transformer.score,
      });
    }
    if (result.lstm) {
      list.push({
        key: "lstm",
        short: "LSTM",
        label: result.lstm.label,
        score: result.lstm.score,
      });
    }
    if (result.baseline) {
      list.push({
        key: "base",
        short: "Base",
        label: result.baseline.label,
        score: result.baseline.score,
      });
    }
    return list;
  }, [result]);

  const modelsAgree =
    activeVerdicts.length >= 2
      ? activeVerdicts.every((v) => v.label === activeVerdicts[0].label)
      : null;

  const scoreDelta =
    activeVerdicts.length === 2
      ? Math.abs(activeVerdicts[0].score - activeVerdicts[1].score)
      : null;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Review Sentiment Analyzer</h1>
          <p className="page-subtitle">
            Score product reviews across three NLP generations: the zero-shot
            DeBERTa-v3 NLI Transformer (for sarcasm and double negation), the
            63k-trained LSTM network, and the TF-IDF + Logistic Regression baseline.
          </p>
        </div>
        <div className="header-meta">
          <span className="tag">
            Short ≤ {shortMax} · Med {shortMax + 1}–{mediumMax} · Long ≥ {mediumMax + 1} words
          </span>
        </div>
      </div>

      <div className="workbench-grid">
        {/* Left Column: Input + Presets */}
        <div>
          <section className="card" aria-label="Review input panel">
            <div className="card-header">
              <div>
                <h2 className="card-title">Review Input</h2>
                <p className="card-subtitle">
                  Choose a classification option and enter review text
                </p>
              </div>
              {liveLengthGroup && (
                <span className="tag mono">
                  {liveWordCount} {liveWordCount === 1 ? "word" : "words"} · {liveLengthGroup}
                </span>
              )}
            </div>

            <div className="card-body">
              <div
                className="model-selector-bar"
                role="radiogroup"
                aria-label="Sentiment model option"
              >
                {modelOptions.map((opt) => {
                  const active = mode === opt.key;
                  return (
                    <button
                      key={opt.key}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      className={`model-option ${active ? "active" : ""}`}
                      onClick={() => {
                        onModeChange(opt.key);
                        if (text.trim() && result) {
                          onAnalyze(text, opt.key);
                        }
                      }}
                    >
                      <div className="model-option-head">
                        <span className="model-option-name">
                          {opt.dot && (
                            <span
                              className={
                                opt.dot === "nli"
                                  ? "dot-nli"
                                  : opt.dot === "lstm"
                                    ? "dot-lstm"
                                    : "dot-base"
                              }
                            />
                          )}
                          {opt.label}
                        </span>
                        <span className="radio-ring" aria-hidden="true">
                          {active && <span className="radio-ring-dot" />}
                        </span>
                      </div>
                      <span className="model-option-desc">{opt.desc}</span>
                    </button>
                  );
                })}
              </div>

              <label htmlFor="review-input" className="sr-only" style={{ position: "absolute", width: 1, height: 1, overflow: "hidden", clip: "rect(0 0 0 0)" }}>
                Product review text
              </label>
              <textarea
                id="review-input"
                className="review-textarea"
                value={text}
                onChange={(e) => onTextChange(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Paste or type a product review (e.g., 'The build quality feels sturdy, but the battery stopped holding a charge after two days. Not recommended.')"
                maxLength={5000}
              />

              {error && (
                <div className="inline-error" role="alert">
                  <AlertCircle size={14} />
                  <span>{error}</span>
                </div>
              )}

              <div className="input-footer">
                <div className="input-stats">
                  <span className="mono">{text.length}/5000 chars</span>
                  <span>·</span>
                  <span className="kbd">Ctrl+Enter</span>
                </div>

                <div className="input-actions">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={onClear}
                    disabled={!text && !result}
                  >
                    <RotateCcw size={13} />
                    Clear
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => onAnalyze()}
                    disabled={loading || !text.trim()}
                  >
                    {loading ? (
                      <>
                        <Loader2 size={14} className="spin" />
                        Analyzing…
                      </>
                    ) : (
                      <>
                        Analyze Sentiment
                        <ArrowRight size={14} />
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </section>

          {/* Preset Sample Reviews */}
          <section className="card preset-section" aria-label="Preset sample reviews">
            <div className="card-header">
              <div>
                <h2 className="card-title">Preset Reviews</h2>
                <p className="card-subtitle">
                  Curated test-set examples and contrast cases — click to run immediately
                </p>
              </div>
              <div className="segmented" role="tablist" aria-label="Filter presets">
                {(["all", "positive", "negative", "mixed"] as PresetFilter[]).map(
                  (f) => (
                    <button
                      key={f}
                      type="button"
                      role="tab"
                      aria-selected={presetFilter === f}
                      className={`seg-btn ${presetFilter === f ? "active" : ""}`}
                      onClick={() => setPresetFilter(f)}
                      style={{ textTransform: "capitalize" }}
                    >
                      {f}
                    </button>
                  ),
                )}
              </div>
            </div>

            <div className="card-body">
              <div className="preset-grid">
                {filteredPresets.map((preset) => {
                  const isSelected = activePresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      className={`preset-item ${isSelected ? "active" : ""}`}
                      onClick={() => onSelectPreset(preset)}
                      title={preset.note}
                    >
                      <div className="preset-top">
                        <span className="preset-title">{preset.title}</span>
                        {preset.expected_label && (
                          <span
                            className={`tag ${
                              preset.expected_label === "positive"
                                ? "tag-pos"
                                : "tag-neg"
                            }`}
                          >
                            {preset.expected_label === "positive"
                              ? "Positive"
                              : "Negative"}
                          </span>
                        )}
                      </div>
                      <span className="preset-snippet">{preset.text}</span>
                      <div className="preset-meta">
                        <span className="mono">{preset.word_count}w</span>
                        <span>·</span>
                        <span>{preset.length_group}</span>
                        <span>·</span>
                        <span>{preset.source}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </section>
        </div>

        {/* Right Column: Sentiment Output Box */}
        <section className="card" aria-label="Sentiment output panel" style={{ position: "sticky", top: 76 }}>
          <div className="card-header">
            <div>
              <h2 className="card-title">Sentiment Output</h2>
              <p className="card-subtitle">
                Live inference from saved model weights
              </p>
            </div>
            {result && (
              <span className="tag">
                {result.mode === "all"
                  ? "All 3 models"
                  : result.mode === "both"
                    ? "Dual check"
                    : result.mode === "transformer"
                      ? "DeBERTa NLI"
                      : result.mode === "lstm"
                        ? "LSTM"
                        : "Baseline"}
              </span>
            )}
          </div>

          <div className="card-body">
            {!result && !loading && (
              <div className="result-empty">
                <div className="result-empty-icon">
                  <SlidersHorizontal size={17} />
                </div>
                <p className="result-empty-title">No review analyzed yet</p>
                <p className="result-empty-desc">
                  Enter a review on the left or select any preset sample to view
                  sentiment polarity, confidence scores, and token-level evidence.
                </p>
              </div>
            )}

            {loading && !result && (
              <div className="result-empty">
                <Loader2 size={20} className="spin" style={{ color: "var(--ink-muted)" }} />
                <p className="result-empty-title">Running inference…</p>
                <p className="result-empty-desc">
                  Scoring tokenized text against the loaded model artifacts.
                </p>
              </div>
            )}

            {result && (
              <div style={{ opacity: loading ? 0.6 : 1, transition: "opacity 0.15s ease" }}>
                {activeVerdicts.length >= 2 && (
                  <div
                    className={`agreement-banner ${
                      modelsAgree ? "" : "disagree"
                    }`}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 500 }}>
                      {modelsAgree ? (
                        <>
                          <Check size={13} />
                          {activeVerdicts.length === 3 ? "All 3 agree" : "Models agree"} (
                          {activeVerdicts[0].label === "positive" ? "Positive" : "Negative"})
                        </>
                      ) : (
                        <>
                          <AlertCircle size={13} />
                          Models disagree ({activeVerdicts.map((v) => `${v.short}: ${v.label === "positive" ? "Pos" : "Neg"}`).join(" · ")})
                        </>
                      )}
                    </span>
                    {scoreDelta !== null && (
                      <span className="mono">Δ {(scoreDelta * 100).toFixed(1)} pp</span>
                    )}
                  </div>
                )}

                <div className="verdict-stack">
                  {result.transformer && (
                    <VerdictCard kind="transformer" data={result.transformer} />
                  )}
                  {result.lstm && <VerdictCard kind="lstm" data={result.lstm} />}
                  {result.baseline && (
                    <VerdictCard kind="baseline" data={result.baseline} />
                  )}
                </div>

                <div className="meta-grid">
                  <div className="meta-cell">
                    <div className="meta-cell-label">Length</div>
                    <div className="meta-cell-val">
                      {result.word_count}w · {result.length_group}
                    </div>
                  </div>
                  <div className="meta-cell">
                    <div className="meta-cell-label">LSTM Bucket Acc</div>
                    <div className="meta-cell-val">
                      {result.bucket_context.lstm_accuracy !== undefined
                        ? `${(result.bucket_context.lstm_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </div>
                  </div>
                  <div className="meta-cell">
                    <div className="meta-cell-label">Base Bucket Acc</div>
                    <div className="meta-cell-val">
                      {result.bucket_context.baseline_accuracy !== undefined
                        ? `${(result.bucket_context.baseline_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </div>
                  </div>
                </div>

                <div className="caveat-note">
                  <strong>Score interpretation:</strong> Confidence indicates the
                  model&apos;s raw output score relative to the <span className="mono">0.50</span>{" "}
                  decision boundary. It is not a calibrated real-world probability.
                  {result.bucket_context.sample_count
                    ? ` Bucket accuracy is measured on n=${result.bucket_context.sample_count} ${result.length_group.toLowerCase()} test reviews.`
                    : ""}
                </div>

                {/* Inspection Tabs */}
                <div className="inspect-box">
                  <div className="underline-tabs" role="tablist" aria-label="Prediction inspection" style={{ flexWrap: "wrap" }}>
                    {result.transformer && (
                      <button
                        type="button"
                        role="tab"
                        aria-selected={effectiveInspectTab === "nli"}
                        className={`underline-tab ${
                          effectiveInspectTab === "nli" ? "active" : ""
                        }`}
                        onClick={() => setInspectTab("nli")}
                      >
                        NLI Entailment
                      </button>
                    )}
                    {result.lstm && (
                      <button
                        type="button"
                        role="tab"
                        aria-selected={effectiveInspectTab === "tokens"}
                        className={`underline-tab ${
                          effectiveInspectTab === "tokens" ? "active" : ""
                        }`}
                        onClick={() => setInspectTab("tokens")}
                      >
                        LSTM Tokens ({result.lstm.total_tokens})
                      </button>
                    )}
                    {result.baseline && (
                      <button
                        type="button"
                        role="tab"
                        aria-selected={effectiveInspectTab === "features"}
                        className={`underline-tab ${
                          effectiveInspectTab === "features" ? "active" : ""
                        }`}
                        onClick={() => setInspectTab("features")}
                      >
                        N-gram Weights ({result.baseline.active_features})
                      </button>
                    )}
                    <button
                      type="button"
                      role="tab"
                      aria-selected={effectiveInspectTab === "cleaned"}
                      className={`underline-tab ${
                        effectiveInspectTab === "cleaned" ? "active" : ""
                      }`}
                      onClick={() => setInspectTab("cleaned")}
                    >
                      Preprocessed Text
                    </button>
                  </div>

                  {effectiveInspectTab === "nli" && result.transformer && (
                    <div className="nli-panel">
                      <div className="nli-row">
                        <div className="nli-row-head">
                          <span className="nli-hyp">&ldquo;{result.transformer.pos_hypothesis}&rdquo;</span>
                          <span className="mono" style={{ fontWeight: 600, color: "var(--pos-ink)" }}>
                            {(result.transformer.entail_praise * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="nli-bar-track">
                          <div
                            className="nli-bar-fill pos"
                            style={{ width: `${Math.max(2, result.transformer.entail_praise * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="nli-row">
                        <div className="nli-row-head">
                          <span className="nli-hyp">&ldquo;{result.transformer.neg_hypothesis}&rdquo;</span>
                          <span className="mono" style={{ fontWeight: 600, color: "var(--neg-ink)" }}>
                            {(result.transformer.entail_criticize * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="nli-bar-track">
                          <div
                            className="nli-bar-fill neg"
                            style={{ width: `${Math.max(2, result.transformer.entail_criticize * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="token-legend" style={{ marginTop: 2 }}>
                        <span>
                          DeBERTa-v3-base-ANLI scores logical entailment against symmetric hypotheses using raw text (punctuation &amp; irony intact).
                        </span>
                      </div>
                    </div>
                  )}

                  {effectiveInspectTab === "tokens" && result.lstm && (
                    <div>
                      <div className="token-flow">
                        {result.lstm.pad_count > 0 && (
                          <span
                            className="token-chip pad"
                            title={`${result.lstm.pad_count} leading zeros added by pre-padding`}
                          >
                            0 × {result.lstm.pad_count} pad
                          </span>
                        )}
                        {result.lstm.tokens.map((t, i) => (
                          <span
                            key={`${t.token}-${i}`}
                            className={`token-chip ${
                              t.is_negation ? "neg" : !t.in_vocab ? "oov" : ""
                            }`}
                            style={{
                              opacity: t.kept_in_window ? 1 : 0.4,
                              textDecoration: t.kept_in_window
                                ? "none"
                                : "line-through",
                            }}
                            title={
                              t.is_negation
                                ? `Negation preserved (vocab ID ${t.id})`
                                : t.in_vocab
                                  ? `Vocab ID ${t.id}`
                                  : `Out of vocabulary → mapped to <OOV> (ID ${t.id})`
                            }
                          >
                            <span>{t.token}</span>
                            <span className="tid">{t.in_vocab ? t.id : "OOV"}</span>
                          </span>
                        ))}
                      </div>
                      <div className="token-legend">
                        <span>Pre-padded sequence length: {result.max_len}</span>
                        {result.lstm.truncated_count > 0 && (
                          <span style={{ color: "var(--neg-ink)" }}>
                            {result.lstm.truncated_count} leading token(s) truncated
                          </span>
                        )}
                        <span>Yellow = negation preserved</span>
                        <span>Dashed = OOV ({result.lstm.oov_count})</span>
                      </div>
                    </div>
                  )}

                  {effectiveInspectTab === "features" && result.baseline && (
                    <div>
                      <div className="feature-list">
                        {result.baseline.top_features.map((feat) => {
                          const isPos = feat.contribution >= 0;
                          const widthPct =
                            (Math.abs(feat.contribution) / maxFeatureAbs) * 50;
                          return (
                            <div key={feat.term} className="feature-row">
                              <span className="feature-term" title={`tfidf=${feat.tfidf}, coef=${feat.weight}`}>
                                {feat.term}
                              </span>
                              <div className="feature-bar-area">
                                <div className="feature-bar-mid" />
                                <div
                                  className={`feature-bar-half ${
                                    isPos ? "pos" : "neg"
                                  }`}
                                  style={{ width: `${Math.max(2, widthPct)}%` }}
                                />
                              </div>
                              <span
                                className={`feature-val ${isPos ? "pos" : "neg"}`}
                              >
                                {isPos ? "+" : ""}
                                {feat.contribution.toFixed(3)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                      <div className="token-legend">
                        <span>
                          Intercept: <span className="mono">{result.baseline.intercept.toFixed(3)}</span>
                        </span>
                        <span>Contribution = TF-IDF × logistic coefficient</span>
                      </div>
                    </div>
                  )}

                  {effectiveInspectTab === "cleaned" && (
                    <div>
                      <div className="cleaned-box">{result.cleaned_text}</div>
                      <div
                        style={{
                          marginTop: 10,
                          display: "flex",
                          flexWrap: "wrap",
                          gap: 6,
                          alignItems: "center",
                        }}
                      >
                        <span className="tag">
                          Contractions expanded: {result.contractions_expanded ? "Yes" : "No"}
                        </span>
                        {result.negations_preserved.length > 0 ? (
                          result.negations_preserved.map((neg) => (
                            <span key={neg} className="tag tag-warn mono">
                              negation kept: &ldquo;{neg}&rdquo;
                            </span>
                          ))
                        ) : (
                          <span className="tag">No negation words detected</span>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Session History */}
      {history.length > 0 && (
        <section className="card history-card" aria-label="Session history">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recent Checks</h2>
              <p className="card-subtitle">
                Session history ({history.length}) — click a row to restore it
              </p>
            </div>
            <button
              type="button"
              className="btn-ghost btn-xs"
              onClick={onClearHistory}
            >
              <Trash2 size={12} />
              Clear history
            </button>
          </div>
          <div className="history-list">
            {history.map((entry) => (
              <button
                key={entry.id}
                type="button"
                className="history-row"
                onClick={() => onLoadHistory(entry)}
              >
                <span className="history-text">
                  {entry.presetTitle ? (
                    <strong style={{ fontWeight: 600, marginRight: 8 }}>
                      {entry.presetTitle}:
                    </strong>
                  ) : null}
                  {entry.result.raw_text}
                </span>
                <span className="tag mono hide-sm">
                  {entry.result.word_count}w · {entry.result.length_group}
                </span>
                {entry.result.transformer && (
                  <span
                    className={`tag ${
                      entry.result.transformer.label === "positive"
                        ? "tag-pos"
                        : "tag-neg"
                    }`}
                  >
                    NLI: {entry.result.transformer.label === "positive" ? "Pos" : "Neg"}{" "}
                    {(entry.result.transformer.confidence * 100).toFixed(0)}%
                  </span>
                )}
                {entry.result.lstm && (
                  <span
                    className={`tag ${
                      entry.result.lstm.label === "positive"
                        ? "tag-pos"
                        : "tag-neg"
                    }`}
                  >
                    LSTM: {entry.result.lstm.label === "positive" ? "Pos" : "Neg"}{" "}
                    {(entry.result.lstm.confidence * 100).toFixed(0)}%
                  </span>
                )}
                {entry.result.baseline && (
                  <span
                    className={`tag hide-sm ${
                      entry.result.baseline.label === "positive"
                        ? "tag-pos"
                        : "tag-neg"
                    }`}
                  >
                    Base: {entry.result.baseline.label === "positive" ? "Pos" : "Neg"}{" "}
                    {(entry.result.baseline.confidence * 100).toFixed(0)}%
                  </span>
                )}
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
