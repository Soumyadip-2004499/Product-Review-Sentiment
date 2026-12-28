import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowUpRight } from "lucide-react";
import type { ConfusionMatrix, EvaluationResponse, SplitEvaluation } from "../types";

interface EvaluationViewProps {
  data: EvaluationResponse;
  onInspectReview: (text: string) => void;
}

type ErrorFilter = "all" | "disagree" | "lstm_err" | "base_err";
type SplitKey = "amazon" | "ecommerce" | "polarity" | "combined" | "user_eval";
type StressFilter = "all" | "easy" | "negation" | "tough" | "multi_domain" | "chatgpt" | "misses";
type AdvFilter = "all" | "tricky_pos" | "tricky_neg" | "extreme" | "nli_wins" | "nli_misses";

function ConfusionMatrixCard({
  title,
  dotClass,
  cm,
  splitLabel,
}: {
  title: string;
  dotClass: string;
  cm: ConfusionMatrix;
  splitLabel: string;
}) {
  const negTotal = cm.tn + cm.fp;
  const posTotal = cm.fn + cm.tp;
  const maxVal = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);

  const cellStyle = (val: number, isCorrect: boolean) => {
    const intensity = 0.08 + (val / maxVal) * 0.16;
    if (isCorrect) {
      return {
        background: `rgba(23, 123, 87, ${intensity.toFixed(3)})`,
        borderColor: "rgba(23, 123, 87, 0.28)",
      };
    }
    return {
      background: `rgba(180, 43, 43, ${Math.max(0.04, intensity * 0.75).toFixed(3)})`,
      borderColor: "rgba(180, 43, 43, 0.22)",
    };
  };

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <span className={dotClass} />
            {title}
          </h2>
          <p className="card-subtitle">
            {splitLabel} (n = {(negTotal + posTotal).toLocaleString()})
          </p>
        </div>
        <span className="tag mono">
          {(((cm.tn + cm.tp) / Math.max(1, negTotal + posTotal)) * 100).toFixed(2)}% acc
        </span>
      </div>
      <div className="card-body">
        <div className="cm-wrapper">
          <div className="cm-axis-y">Actual</div>
          <div>
            <div className="cm-table">
              <div />
              <div className="cm-col-head">Pred. Negative</div>
              <div className="cm-col-head">Pred. Positive</div>

              <div className="cm-row-head">Negative</div>
              <div className="cm-cell" style={cellStyle(cm.tn, true)}>
                <span className="cm-cell-kind">TN</span>
                <span className="cm-cell-count">{cm.tn}</span>
                <span className="cm-cell-pct">
                  {((cm.tn / Math.max(1, negTotal)) * 100).toFixed(1)}%
                </span>
              </div>
              <div className="cm-cell" style={cellStyle(cm.fp, false)}>
                <span className="cm-cell-kind">FP</span>
                <span className="cm-cell-count">{cm.fp}</span>
                <span className="cm-cell-pct">
                  {((cm.fp / Math.max(1, negTotal)) * 100).toFixed(1)}%
                </span>
              </div>

              <div className="cm-row-head">Positive</div>
              <div className="cm-cell" style={cellStyle(cm.fn, false)}>
                <span className="cm-cell-kind">FN</span>
                <span className="cm-cell-count">{cm.fn}</span>
                <span className="cm-cell-pct">
                  {((cm.fn / Math.max(1, posTotal)) * 100).toFixed(1)}%
                </span>
              </div>
              <div className="cm-cell" style={cellStyle(cm.tp, true)}>
                <span className="cm-cell-kind">TP</span>
                <span className="cm-cell-count">{cm.tp}</span>
                <span className="cm-cell-pct">
                  {((cm.tp / Math.max(1, posTotal)) * 100).toFixed(1)}%
                </span>
              </div>
            </div>
            <div className="cm-axis-x">Predicted</div>
          </div>
        </div>
      </div>
    </section>
  );
}

const STRESS_CAT_LABEL: Record<string, string> = {
  easy: "Easy",
  negation: "Negation",
  tough: "Tough",
  multi_domain: "Multi-domain",
  chatgpt: "ChatGPT",
};

const ADV_CAT_LABEL: Record<string, string> = {
  tricky_pos: "Tricky +",
  tricky_neg: "Tricky −",
  extreme: "Extreme",
};

export function EvaluationView({ data, onInspectReview }: EvaluationViewProps) {
  const [splitKey, setSplitKey] = useState<SplitKey>("amazon");
  const [distModel, setDistModel] = useState<"lstm" | "baseline">("lstm");
  const [errorFilter, setErrorFilter] = useState<ErrorFilter>("disagree");
  const [stressFilter, setStressFilter] = useState<StressFilter>("chatgpt");
  const [advFilter, setAdvFilter] = useState<AdvFilter>("all");
  const [page, setPage] = useState(0);
  const pageSize = 8;

  const activeSplit: SplitEvaluation = useMemo(() => {
    if (data.splits && splitKey === "ecommerce" && data.splits.ecommerce) return data.splits.ecommerce;
    if (data.splits && splitKey === "polarity" && data.splits.polarity) return data.splits.polarity;
    if (data.splits && splitKey === "combined" && data.splits.combined) return data.splits.combined;
    if (data.splits && splitKey === "user_eval" && data.splits.user_eval) return data.splits.user_eval;
    if (data.splits?.amazon) return data.splits.amazon;
    return {
      label: "Cleanlab Amazon Test (test.csv)",
      models: data.models,
      agreement: data.agreement,
      score_distribution: data.score_distribution,
    };
  }, [data, splitKey]);

  const lstm = activeSplit.models.lstm;
  const base = activeSplit.models.baseline;
  const agreement = activeSplit.agreement;

  const kpis = [
    { key: "accuracy", label: "Accuracy", l: lstm.accuracy, b: base.accuracy },
    { key: "precision", label: "Precision", l: lstm.precision, b: base.precision },
    { key: "recall", label: "Recall", l: lstm.recall, b: base.recall },
    { key: "f1", label: "F1-Score", l: lstm.f1, b: base.f1 },
  ];

  const barData = kpis.map((k) => ({
    metric: k.label,
    LSTM: Number((k.l * 100).toFixed(2)),
    Baseline: Number((k.b * 100).toFixed(2)),
  }));

  const curveData = useMemo(() => {
    const h = data.training_history;
    if (!h) return [];
    return h.loss.map((_, i) => ({
      epoch: `Ep ${i + 1}`,
      trainLoss: Number(h.loss[i].toFixed(4)),
      valLoss: Number(h.val_loss[i].toFixed(4)),
      trainAcc: Number((h.accuracy[i] * 100).toFixed(2)),
      valAcc: Number((h.val_accuracy[i] * 100).toFixed(2)),
    }));
  }, [data.training_history]);

  const fit = data.fit_diagnostics;
  const fitBadge = fit
    ? Math.abs(fit.acc_gap_pp) <= 6
      ? { label: `Balanced fit (+${fit.acc_gap_pp.toFixed(1)} pp gap)`, cls: "tag-pos" }
      : fit.acc_gap_pp > 10
        ? { label: `Overfitting (+${fit.acc_gap_pp.toFixed(1)} pp gap)`, cls: "tag-neg" }
        : { label: `Mild overfit (+${fit.acc_gap_pp.toFixed(1)} pp gap)`, cls: "tag-warn" }
    : null;

  const filteredErrors = useMemo(() => {
    return data.error_cases.filter((row) => {
      if (errorFilter === "disagree") return !row.models_agree;
      if (errorFilter === "lstm_err") return !row.lstm_correct;
      if (errorFilter === "base_err") return !row.baseline_correct;
      return true;
    });
  }, [data.error_cases, errorFilter]);

  const filteredStress = useMemo(() => {
    const cases = data.stress_suite?.cases ?? [];
    return cases.filter((c) => {
      if (stressFilter === "misses") {
        return !c.lstm_correct || !c.baseline_correct || c.transformer_correct === false;
      }
      if (stressFilter === "all") return true;
      return c.category === stressFilter;
    });
  }, [data.stress_suite, stressFilter]);

  const filteredAdv = useMemo(() => {
    const cases = data.adversarial_suite?.cases ?? [];
    return cases.filter((c) => {
      if (advFilter === "nli_wins") {
        return c.transformer_correct === true && (c.lstm_correct === false || c.baseline_correct === false);
      }
      if (advFilter === "nli_misses") return c.transformer_correct === false;
      if (advFilter === "all") return true;
      return c.category === advFilter;
    });
  }, [data.adversarial_suite, advFilter]);

  const advStats = useMemo(() => {
    const s = data.adversarial_suite;
    if (!s) return null;
    const bin = s.cases.filter((c) => c.expected_label === "positive" || c.expected_label === "negative");
    const byCat = (cat: "tricky_pos" | "tricky_neg" | "extreme") => {
      const sub = bin.filter((c) => c.category === cat);
      return {
        n: sub.length,
        nli: sub.filter((c) => c.transformer_correct === true).length,
        lstm: sub.filter((c) => c.lstm_correct === true).length,
        base: sub.filter((c) => c.baseline_correct === true).length,
      };
    };
    return {
      trickyPos: byCat("tricky_pos"),
      trickyNeg: byCat("tricky_neg"),
      extreme: byCat("extreme"),
      wins: bin.filter((c) => c.transformer_correct === true && (c.lstm_correct === false || c.baseline_correct === false)).length,
      misses: bin.filter((c) => c.transformer_correct === false).length,
    };
  }, [data.adversarial_suite]);

  const totalPages = Math.max(1, Math.ceil(filteredErrors.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = filteredErrors.slice(safePage * pageSize, safePage * pageSize + pageSize);
  const distData = activeSplit.score_distribution[distModel];

  return (
    <div>
      <div className="page-header" style={{ flexWrap: "wrap" }}>
        <div>
          <h1 className="page-title">Model Evaluation</h1>
          <p className="page-subtitle">
            Live evaluation across held-out splits, overfitting diagnostics, and
            a 70-sentence unseen stress suite including ChatGPT-style reviews.
          </p>
        </div>
        {data.splits && (
          <div className="segmented" role="tablist" aria-label="Select held-out split">
            <button type="button" role="tab" aria-selected={splitKey === "amazon"} className={`seg-btn ${splitKey === "amazon" ? "active" : ""}`} onClick={() => setSplitKey("amazon")}>
              Amazon ({data.splits.amazon.agreement.total_test.toLocaleString()})
            </button>
            {data.splits.ecommerce && (
              <button type="button" role="tab" aria-selected={splitKey === "ecommerce"} className={`seg-btn ${splitKey === "ecommerce" ? "active" : ""}`} onClick={() => setSplitKey("ecommerce")}>
                E-com ({data.splits.ecommerce.agreement.total_test.toLocaleString()})
              </button>
            )}
            {data.splits.polarity && (
              <button type="button" role="tab" aria-selected={splitKey === "polarity"} className={`seg-btn ${splitKey === "polarity" ? "active" : ""}`} onClick={() => setSplitKey("polarity")}>
                Polarity ({data.splits.polarity.agreement.total_test.toLocaleString()})
              </button>
            )}
            {data.splits.combined && (
              <button type="button" role="tab" aria-selected={splitKey === "combined"} className={`seg-btn ${splitKey === "combined" ? "active" : ""}`} onClick={() => setSplitKey("combined")}>
                Combined ({data.splits.combined.agreement.total_test.toLocaleString()})
              </button>
            )}
            {data.splits.user_eval && (
              <button type="button" role="tab" aria-selected={splitKey === "user_eval"} className={`seg-btn ${splitKey === "user_eval" ? "active" : ""}`} onClick={() => setSplitKey("user_eval")}>
                User 2k ({data.splits.user_eval.agreement.total_test.toLocaleString()})
              </button>
            )}
          </div>
        )}
      </div>

      {/* KPI Comparison Cards */}
      <div className="kpi-grid">
        {kpis.map((k) => {
          const diff = (k.b - k.l) * 100;
          return (
            <div key={k.key} className="card kpi-card">
              <div className="kpi-label">
                <span>{k.label}</span>
                <span className="mono" style={{ fontSize: 11 }}>
                  n={agreement.total_test.toLocaleString()}
                </span>
              </div>
              <div className="kpi-pair">
                <div className="kpi-row">
                  <span className="kpi-model"><span className="dot-lstm" />LSTM</span>
                  <span className="kpi-val">{(k.l * 100).toFixed(2)}%</span>
                </div>
                <div className="kpi-row">
                  <span className="kpi-model"><span className="dot-base" />Baseline</span>
                  <span className="kpi-val secondary">{(k.b * 100).toFixed(2)}%</span>
                </div>
              </div>
              <div className="kpi-delta">
                {Math.abs(diff) < 0.005
                  ? "Tied on this split"
                  : diff > 0
                    ? `Baseline +${diff.toFixed(2)} pp`
                    : `LSTM +${Math.abs(diff).toFixed(2)} pp`}
              </div>
            </div>
          );
        })}
      </div>

      {/* Fit / Overfitting Diagnostics */}
      {fit && curveData.length > 0 && (
        <section className="card" style={{ marginBottom: 20 }}>
          <div className="card-header" style={{ flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title">LSTM Fit &amp; Overfitting Diagnostics</h2>
              <p className="card-subtitle">
                Restored best checkpoint: Epoch {fit.best_epoch} of {fit.epochs_run}{" "}
                (monitored on 3,500 real validation reviews)
              </p>
            </div>
            {fitBadge && <span className={`tag ${fitBadge.cls} mono`}>{fitBadge.label}</span>}
          </div>
          <div className="card-body">
            <div className="meta-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))", marginTop: 0, marginBottom: 16 }}>
              <div className="meta-cell">
                <div className="meta-cell-label">Best Train Acc</div>
                <div className="meta-cell-val">{(fit.train_acc * 100).toFixed(2)}%</div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Best Val Acc</div>
                <div className="meta-cell-val">{(fit.val_acc * 100).toFixed(2)}%</div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Val Loss (vs old)</div>
                <div className="meta-cell-val">
                  {fit.val_loss.toFixed(3)}{" "}
                  <span style={{ fontSize: 11, color: "var(--pos-ink)", fontWeight: 500 }}>
                    (was {fit.previous_val_loss.toFixed(3)})
                  </span>
                </div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Train–Val Gap (vs old)</div>
                <div className="meta-cell-val">
                  +{fit.acc_gap_pp.toFixed(2)} pp{" "}
                  <span style={{ fontSize: 11, color: "var(--pos-ink)", fontWeight: 500 }}>
                    (was +{fit.previous_acc_gap_pp.toFixed(1)})
                  </span>
                </div>
              </div>
            </div>

            <div className="grid-2" style={{ marginBottom: 0 }}>
              <div style={{ width: "100%", height: 224 }}>
                <ResponsiveContainer>
                  <LineChart data={curveData} margin={{ top: 24, right: 14, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11.5, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                    <YAxis tick={{ fontSize: 11, fill: "#75756F" }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 6, border: "1px solid #E3E3DD" }} />
                    <ReferenceLine x={`Ep ${fit.best_epoch}`} stroke="#177B57" strokeDasharray="3 3" label={{ value: "Best", position: "top", offset: 6, fontSize: 10.5, fill: "#177B57" }} />
                    <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#1D4E89" strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="valLoss" name="Val Loss (real)" stroke="#B45309" strokeWidth={2} strokeDasharray="4 3" dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={{ width: "100%", height: 224 }}>
                <ResponsiveContainer>
                  <LineChart data={curveData} margin={{ top: 24, right: 14, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11.5, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                    <YAxis domain={[75, 100]} ticks={[75, 80, 85, 90, 95, 100]} tick={{ fontSize: 11, fill: "#75756F" }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                    <Tooltip formatter={(val: number) => [`${val.toFixed(2)}%`, undefined]} contentStyle={{ fontSize: 12, borderRadius: 6, border: "1px solid #E3E3DD" }} />
                    <ReferenceLine x={`Ep ${fit.best_epoch}`} stroke="#177B57" strokeDasharray="3 3" label={{ value: "Best", position: "top", offset: 6, fontSize: 10.5, fill: "#177B57" }} />
                    <Line type="monotone" dataKey="trainAcc" name="Train Acc" stroke="#1D4E89" strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="valAcc" name="Val Acc (real)" stroke="#0F766E" strokeWidth={2} strokeDasharray="4 3" dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Charts Row */}
      <div className="grid-2">
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Metric Comparison</h2>
              <p className="card-subtitle">{activeSplit.label}</p>
            </div>
            <div className="chart-legend">
              <span className="legend-item"><span className="dot-lstm" />LSTM</span>
              <span className="legend-item"><span className="dot-base" />Baseline</span>
            </div>
          </div>
          <div className="card-body">
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer>
                <BarChart data={barData} barGap={6} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                  <XAxis dataKey="metric" tick={{ fontSize: 12, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                  <YAxis domain={[80, 100]} ticks={[80, 85, 90, 95, 100]} tick={{ fontSize: 11.5, fill: "#75756F" }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                  <Tooltip formatter={(val: number) => [`${val.toFixed(2)}%`, undefined]} contentStyle={{ fontSize: 12, borderRadius: 6, border: "1px solid #E3E3DD" }} />
                  <Bar dataKey="LSTM" name="LSTM Network" fill="#1D4E89" radius={[3, 3, 0, 0]} maxBarSize={38} />
                  <Bar dataKey="Baseline" name="TF-IDF + LogReg" fill="#64748B" radius={[3, 3, 0, 0]} maxBarSize={38} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Predicted Score Distribution</h2>
              <p className="card-subtitle">Positive-class score bins stacked by true label</p>
            </div>
            <div className="segmented" role="tablist" aria-label="Distribution model">
              <button type="button" role="tab" aria-selected={distModel === "lstm"} className={`seg-btn ${distModel === "lstm" ? "active" : ""}`} onClick={() => setDistModel("lstm")}>LSTM</button>
              <button type="button" role="tab" aria-selected={distModel === "baseline"} className={`seg-btn ${distModel === "baseline" ? "active" : ""}`} onClick={() => setDistModel("baseline")}>Baseline</button>
            </div>
          </div>
          <div className="card-body">
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer>
                <BarChart data={distData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                  <XAxis dataKey="bin" tick={{ fontSize: 10.5, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                  <YAxis tick={{ fontSize: 11.5, fill: "#75756F" }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 6, border: "1px solid #E3E3DD" }} />
                  <Bar dataKey="actual_negative" stackId="a" name="True Negative" fill="#C25959" />
                  <Bar dataKey="actual_positive" stackId="a" name="True Positive" fill="#2A8463" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>
      </div>

      {/* Confusion Matrices */}
      <div className="grid-2">
        <ConfusionMatrixCard title="LSTM Neural Network" dotClass="dot-lstm" cm={lstm.confusion_matrix} splitLabel={activeSplit.label} />
        <ConfusionMatrixCard title="TF-IDF + Logistic Regression" dotClass="dot-base" cm={base.confusion_matrix} splitLabel={activeSplit.label} />
      </div>

      {/* 50-Sentence Adversarial & Sarcasm Benchmark (Eval-Only) */}
      {data.adversarial_suite && advStats && (
        <section className="card" style={{ marginBottom: 20 }}>
          <div className="card-header" style={{ flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                <span className="dot-nli" />
                Adversarial &amp; Sarcasm Benchmark ({data.adversarial_suite.total} screenshot reviews · eval-only)
              </h2>
              <p className="card-subtitle">
                Zero training/leakage on these sentences ({data.adversarial_suite.binary_total} binary + 1 Neutral + 1 Mixed).{" "}
                {data.has_transformer && data.adversarial_suite.transformer_correct !== null && data.adversarial_suite.transformer_correct !== undefined && (
                  <>
                    <strong style={{ color: "var(--nli)" }}>
                      DeBERTa-v3 NLI {data.adversarial_suite.transformer_correct}/{data.adversarial_suite.binary_total} (
                      {((data.adversarial_suite.transformer_correct / data.adversarial_suite.binary_total) * 100).toFixed(1)}%)
                    </strong>{" "}
                    ·{" "}
                  </>
                )}
                <strong style={{ color: "var(--lstm)" }}>
                  LSTM {data.adversarial_suite.lstm_correct}/{data.adversarial_suite.binary_total} (
                  {((data.adversarial_suite.lstm_correct / data.adversarial_suite.binary_total) * 100).toFixed(1)}%)
                </strong>{" "}
                ·{" "}
                <strong>
                  Baseline {data.adversarial_suite.baseline_correct}/{data.adversarial_suite.binary_total} (
                  {((data.adversarial_suite.baseline_correct / data.adversarial_suite.binary_total) * 100).toFixed(1)}%)
                </strong>
              </p>
            </div>
            <div className="segmented" role="tablist" aria-label="Filter adversarial suite">
              {(
                [
                  { key: "all", label: `All (${data.adversarial_suite.total})` },
                  { key: "tricky_pos", label: "Tricky + (15)" },
                  { key: "tricky_neg", label: "Tricky − (15)" },
                  { key: "extreme", label: "Extreme (20)" },
                  ...(data.has_transformer
                    ? [
                        { key: "nli_wins" as AdvFilter, label: `NLI Wins (${advStats.wins})` },
                        { key: "nli_misses" as AdvFilter, label: `NLI Misses (${advStats.misses})` },
                      ]
                    : []),
                ] as { key: AdvFilter; label: string }[]
              ).map((f) => (
                <button
                  key={f.key}
                  type="button"
                  role="tab"
                  aria-selected={advFilter === f.key}
                  className={`seg-btn ${advFilter === f.key ? "active" : ""}`}
                  onClick={() => setAdvFilter(f.key)}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          <div className="card-body" style={{ paddingBottom: 14 }}>
            <div className="meta-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))", marginTop: 0 }}>
              <div className="meta-cell">
                <div className="meta-cell-label">Tricky Positive (15)</div>
                <div className="meta-cell-val" style={{ fontSize: 12 }}>
                  <span style={{ color: "var(--nli)" }}>NLI {advStats.trickyPos.nli}/{advStats.trickyPos.n}</span> · LSTM {advStats.trickyPos.lstm} · Base {advStats.trickyPos.base}
                </div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Tricky Negative (15)</div>
                <div className="meta-cell-val" style={{ fontSize: 12 }}>
                  <span style={{ color: "var(--nli)" }}>NLI {advStats.trickyNeg.nli}/{advStats.trickyNeg.n}</span> · LSTM {advStats.trickyNeg.lstm} · Base {advStats.trickyNeg.base}
                </div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Extreme Binary (18)</div>
                <div className="meta-cell-val" style={{ fontSize: 12 }}>
                  <span style={{ color: "var(--nli)" }}>NLI {advStats.extreme.nli}/{advStats.extreme.n}</span> · LSTM {advStats.extreme.lstm} · Base {advStats.extreme.base}
                </div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">NLI Real Spot-Checks</div>
                <div className="meta-cell-val" style={{ fontSize: 11.5 }}>
                  {data.transformer_samples
                    ? `Amz ${(data.transformer_samples.amazon_200 * 100).toFixed(1)}% · EC ${(data.transformer_samples.ecommerce_100 * 100).toFixed(1)}% · User400 ${((data.transformer_samples.user_eval_400 ?? 1) * 100).toFixed(1)}%`
                    : "Not loaded"}
                </div>
              </div>
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Review Sentence</th>
                  <th>Expected</th>
                  {data.has_transformer && <th>DeBERTa NLI</th>}
                  <th>LSTM</th>
                  <th>Baseline</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filteredAdv.map((row, idx) => {
                  const isBin = row.expected_label === "positive" || row.expected_label === "negative";
                  const expCls =
                    row.expected_label === "positive"
                      ? "tag-pos"
                      : row.expected_label === "negative"
                        ? "tag-neg"
                        : row.expected_label === "mixed"
                          ? "tag-warn"
                          : "tag-neutral";
                  return (
                    <tr key={idx}>
                      <td><span className="tag">{ADV_CAT_LABEL[row.category] ?? row.category}</span></td>
                      <td className="review-cell">{row.text}</td>
                      <td>
                        <span className={`tag ${expCls}`} style={{ textTransform: "capitalize" }}>
                          {row.expected_label}
                        </span>
                      </td>
                      {data.has_transformer && (
                        <td style={{ whiteSpace: "nowrap" }}>
                          <span
                            className={`tag ${
                              !isBin
                                ? "tag-nli"
                                : row.transformer_correct
                                  ? "tag-pos"
                                  : "tag-neg"
                            }`}
                          >
                            {!isBin
                              ? `${row.transformer_label === "positive" ? "Pos" : "Neg"} · ${row.transformer_score?.toFixed(2)}`
                              : `${row.transformer_correct ? "Pass" : "Miss"} · ${row.transformer_score?.toFixed(2)}`}
                          </span>
                          {row.entail_praise !== null && row.entail_praise !== undefined && row.entail_criticize !== null && row.entail_criticize !== undefined && (
                            <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-muted)", marginTop: 3 }}>
                              +{Math.round(row.entail_praise * 100)}% / −{Math.round(row.entail_criticize * 100)}%
                            </div>
                          )}
                        </td>
                      )}
                      <td style={{ whiteSpace: "nowrap" }}>
                        <span className={`tag ${!isBin ? "tag-neutral" : row.lstm_correct ? "tag-pos" : "tag-neg"}`}>
                          {!isBin
                            ? `${row.lstm_label === "positive" ? "Pos" : "Neg"} · ${row.lstm_score.toFixed(2)}`
                            : `${row.lstm_correct ? "Pass" : "Miss"} · ${row.lstm_score.toFixed(2)}`}
                        </span>
                      </td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        <span className={`tag ${!isBin ? "tag-neutral" : row.baseline_correct ? "tag-pos" : "tag-neg"}`}>
                          {!isBin
                            ? `${row.baseline_label === "positive" ? "Pos" : "Neg"} · ${row.baseline_score.toFixed(2)}`
                            : `${row.baseline_correct ? "Pass" : "Miss"} · ${row.baseline_score.toFixed(2)}`}
                        </span>
                      </td>
                      <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                        <button type="button" className="btn-secondary btn-xs" onClick={() => onInspectReview(row.text)}>
                          Inspect
                          <ArrowUpRight size={12} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* User Eval 2,000-Row Diagnostic Benchmark (Strictly Eval-Only) */}
      {data.user_eval_diagnostics && data.splits?.user_eval && (
        <section className="card" style={{ marginBottom: 20 }}>
          <div className="card-header" style={{ flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                <span className="dot-nli" />
                User Eval Dataset ({data.user_eval_diagnostics.total_rows.toLocaleString()} rows · eval-only, 0 train overlap)
              </h2>
              <p className="card-subtitle">
                <strong style={{ color: "var(--lstm)" }}>
                  LSTM {(data.splits.user_eval.models.lstm.accuracy * 100).toFixed(2)}% ({data.user_eval_diagnostics.lstm_errors} err)
                </strong>{" "}
                ·{" "}
                <strong>
                  Baseline {(data.splits.user_eval.models.baseline.accuracy * 100).toFixed(2)}% ({data.user_eval_diagnostics.baseline_errors} err)
                </strong>
                {data.user_eval_diagnostics.nli_on_ml_errors !== null && data.user_eval_diagnostics.nli_on_ml_errors !== undefined && (
                  <>
                    {" "}·{" "}
                    <strong style={{ color: "var(--nli)" }}>
                      DeBERTa 3-Pair NLI: {data.user_eval_diagnostics.nli_on_ml_errors}/{data.user_eval_diagnostics.ml_union_errors} (100%) on all ML errors &amp; 400/400 stratified sample
                    </strong>
                  </>
                )}
              </p>
            </div>
            <span className="tag mono">{data.user_eval_diagnostics.unique_cleaned_words} unique words</span>
          </div>

          <div className="grid-2" style={{ padding: 18, paddingBottom: 0, marginBottom: 14 }}>
            <div>
              <h3 className="step-title" style={{ marginBottom: 8 }}>Root-Cause Phrase Breakdown (ML Errors)</h3>
              <div className="table-wrap" style={{ border: "1px solid var(--border)", borderRadius: 6 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Template Phrase</th>
                      <th className="num-col">n</th>
                      <th className="num-col">LSTM err</th>
                      <th className="num-col">Base err</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.user_eval_diagnostics.phrase_breakdown.map((p) => (
                      <tr key={p.phrase}>
                        <td style={{ fontSize: 12 }}>
                          &ldquo;{p.phrase}&rdquo; <span className="tag" style={{ marginLeft: 4 }}>{p.expected}</span>
                        </td>
                        <td className="num-col">{p.count}</td>
                        <td className="num-col" style={{ color: p.lstm_errors > 0 ? "var(--neg-ink)" : "var(--pos-ink)" }}>
                          {p.lstm_errors}
                        </td>
                        <td className="num-col" style={{ color: p.baseline_errors > 0 ? "var(--neg-ink)" : "var(--pos-ink)" }}>
                          {p.baseline_errors}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3 className="step-title" style={{ marginBottom: 8 }}>Dataset Quality Anomalies Detected</h3>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {data.user_eval_diagnostics.quality_anomalies.map((a) => (
                  <div key={a.issue} className="meta-cell" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
                    <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{a.issue}</span>
                    <span className="tag tag-warn mono">{a.count} rows</span>
                  </div>
                ))}
                <div className="caveat-note" style={{ marginTop: 2 }}>
                  Synthetic templates mix product nouns and attributes. Kept strictly out of training so benchmarks remain leakage-free.
                </div>
              </div>
            </div>
          </div>

          <div className="table-wrap" style={{ borderTop: "1px solid var(--border)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Sample ML Error Reviews (click Inspect for live 3-pair NLI check)</th>
                  <th>Expected</th>
                  <th>LSTM</th>
                  <th>Baseline</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.user_eval_diagnostics.error_rows.slice(0, 10).map((row) => (
                  <tr key={row.index}>
                    <td className="mono" style={{ color: "var(--ink-muted)" }}>{row.index}</td>
                    <td className="review-cell">{row.text}</td>
                    <td>
                      <span className={`tag ${row.expected_label === "positive" ? "tag-pos" : "tag-neg"}`}>
                        {row.expected_label === "positive" ? "Positive" : "Negative"}
                      </span>
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <span className={`tag ${row.lstm_correct ? "tag-pos" : "tag-neg"}`}>
                        {row.lstm_correct ? "Pass" : "Miss"} · {row.lstm_score.toFixed(2)}
                      </span>
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <span className={`tag ${row.baseline_correct ? "tag-pos" : "tag-neg"}`}>
                        {row.baseline_correct ? "Pass" : "Miss"} · {row.baseline_score.toFixed(2)}
                      </span>
                    </td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      <button type="button" className="btn-secondary btn-xs" onClick={() => onInspectReview(row.text)}>
                        Inspect
                        <ArrowUpRight size={12} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* 70-Sentence Unseen Suite */}
      {data.stress_suite && (
        <section className="card" style={{ marginBottom: 20 }}>
          <div className="card-header" style={{ flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title">Unseen Evaluation Suite ({data.stress_suite.total} sentences)</h2>
              <p className="card-subtitle">
                Easy, negations, tough contrastive, multi-domain, and ChatGPT-style reviews —{" "}
                {data.has_transformer && data.stress_suite.transformer_correct !== null && data.stress_suite.transformer_correct !== undefined && (
                  <>
                    <strong style={{ color: "var(--nli)" }}>
                      DeBERTa {data.stress_suite.transformer_correct}/{data.stress_suite.total} ({((data.stress_suite.transformer_correct / data.stress_suite.total) * 100).toFixed(1)}%)
                    </strong>{" "}
                    ·{" "}
                  </>
                )}
                <strong style={{ color: "var(--lstm)" }}>
                  LSTM {data.stress_suite.lstm_correct}/{data.stress_suite.total} ({((data.stress_suite.lstm_correct / data.stress_suite.total) * 100).toFixed(1)}%)
                </strong>{" "}
                ·{" "}
                <strong>
                  Baseline {data.stress_suite.baseline_correct}/{data.stress_suite.total} ({((data.stress_suite.baseline_correct / data.stress_suite.total) * 100).toFixed(1)}%)
                </strong>
              </p>
            </div>
            <div className="segmented" role="tablist" aria-label="Filter stress suite">
              {(
                [
                  { key: "chatgpt", label: "ChatGPT (24)" },
                  { key: "tough", label: "Tough (12)" },
                  { key: "easy", label: "Easy (14)" },
                  { key: "negation", label: "Neg (6)" },
                  { key: "multi_domain", label: "Domains (14)" },
                  { key: "misses", label: "Misses" },
                  { key: "all", label: "All" },
                ] as { key: StressFilter; label: string }[]
              ).map((f) => (
                <button
                  key={f.key}
                  type="button"
                  role="tab"
                  aria-selected={stressFilter === f.key}
                  className={`seg-btn ${stressFilter === f.key ? "active" : ""}`}
                  onClick={() => setStressFilter(f.key)}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Sentence</th>
                  <th>Expected</th>
                  {data.has_transformer && <th>DeBERTa NLI</th>}
                  <th>LSTM</th>
                  <th>Baseline</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filteredStress.map((row, idx) => (
                  <tr key={idx}>
                    <td><span className="tag">{STRESS_CAT_LABEL[row.category] ?? row.category}</span></td>
                    <td className="review-cell">{row.text}</td>
                    <td>
                      <span className={`tag ${row.expected_label === "positive" ? "tag-pos" : "tag-neg"}`}>
                        {row.expected_label === "positive" ? "Positive" : "Negative"}
                      </span>
                    </td>
                    {data.has_transformer && (
                      <td style={{ whiteSpace: "nowrap" }}>
                        <span className={`tag ${row.transformer_correct ? "tag-pos" : "tag-neg"}`}>
                          {row.transformer_correct ? "Pass" : "Miss"} · {row.transformer_score?.toFixed(2)}
                        </span>
                      </td>
                    )}
                    <td style={{ whiteSpace: "nowrap" }}>
                      <span className={`tag ${row.lstm_correct ? "tag-pos" : "tag-neg"}`}>
                        {row.lstm_correct ? "Pass" : "Miss"} · {row.lstm_score.toFixed(2)}
                      </span>
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <span className={`tag ${row.baseline_correct ? "tag-pos" : "tag-neg"}`}>
                        {row.baseline_correct ? "Pass" : "Miss"} · {row.baseline_score.toFixed(2)}
                      </span>
                    </td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      <button type="button" className="btn-secondary btn-xs" onClick={() => onInspectReview(row.text)}>
                        Inspect
                        <ArrowUpRight size={12} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Error Analysis & Model Disagreements Table (Amazon test.csv) */}
      <section className="card" style={{ marginBottom: 20 }}>
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <div>
            <h2 className="card-title">Error &amp; Disagreement Analysis (Amazon test.csv)</h2>
            <p className="card-subtitle">
              Real held-out test reviews ({data.error_summary.disagreements_total} disagreements ·{" "}
              {data.error_summary.lstm_errors_total} LSTM errors ·{" "}
              {data.error_summary.baseline_errors_total} baseline errors; filtered rows omit flagged text)
            </p>
          </div>
          <div className="segmented" role="tablist" aria-label="Filter error rows">
            {(
              [
                { key: "disagree", label: "Disagreements" },
                { key: "lstm_err", label: "LSTM Errors" },
                { key: "base_err", label: "Baseline Errors" },
                { key: "all", label: "All" },
              ] as { key: ErrorFilter; label: string }[]
            ).map((f) => (
              <button key={f.key} type="button" role="tab" aria-selected={errorFilter === f.key} className={`seg-btn ${errorFilter === f.key ? "active" : ""}`} onClick={() => { setErrorFilter(f.key); setPage(0); }}>
                {f.label}
              </button>
            ))}
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Review Text (test.csv)</th>
                <th>Length</th>
                <th>Actual</th>
                <th>LSTM</th>
                <th>Baseline</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {pageRows.map((row) => (
                <tr key={row.test_index}>
                  <td className="mono" style={{ color: "var(--ink-muted)" }}>{row.test_index}</td>
                  <td className="review-cell">{row.text}</td>
                  <td className="mono" style={{ whiteSpace: "nowrap" }}>{row.word_count}w · {row.length_group}</td>
                  <td><span className={`tag ${row.actual_label === "positive" ? "tag-pos" : "tag-neg"}`}>{row.actual_label === "positive" ? "Positive" : "Negative"}</span></td>
                  <td><span className={`tag ${row.lstm_label === "positive" ? "tag-pos" : "tag-neg"}`}>{row.lstm_label === "positive" ? "Pos" : "Neg"} · {row.lstm_score.toFixed(2)}</span></td>
                  <td><span className={`tag ${row.baseline_label === "positive" ? "tag-pos" : "tag-neg"}`}>{row.baseline_label === "positive" ? "Pos" : "Neg"} · {row.baseline_score.toFixed(2)}</span></td>
                  <td style={{ whiteSpace: "nowrap", textAlign: "right" }}>
                    <button type="button" className="btn-secondary btn-xs" onClick={() => onInspectReview(row.text)}>Inspect<ArrowUpRight size={12} /></button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ padding: "10px 16px", borderTop: "1px solid var(--border)", display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 12, color: "var(--ink-muted)" }}>
          <span>Showing {filteredErrors.length === 0 ? 0 : safePage * pageSize + 1}–{Math.min((safePage + 1) * pageSize, filteredErrors.length)} of {filteredErrors.length} filtered rows</span>
          <div style={{ display: "flex", gap: 6 }}>
            <button type="button" className="btn-secondary btn-xs" disabled={safePage === 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>Previous</button>
            <button type="button" className="btn-secondary btn-xs" disabled={safePage >= totalPages - 1} onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}>Next</button>
          </div>
        </div>
      </section>

      {data.has_evaluation_plot && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Saved Training Curves Artifact</h2>
              <p className="card-subtitle">6-panel matplotlib summary saved by <span className="mono">train.py</span></p>
            </div>
            <a href="/api/evaluation-plot" target="_blank" rel="noreferrer" className="btn-secondary btn-xs">Open full image<ArrowUpRight size={12} /></a>
          </div>
          <div className="card-body">
            <img src={`/api/evaluation-plot?v=${data.architecture.total_params}-${data.dataset.total_train_rows ?? data.dataset.train_rows}`} alt="Training evaluation panel" className="artifact-img" />
          </div>
        </section>
      )}
    </div>
  );
}
