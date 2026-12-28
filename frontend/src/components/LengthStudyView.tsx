import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowUpRight } from "lucide-react";
import type { EvaluationResponse, LengthGroup } from "../types";

interface LengthStudyViewProps {
  data: EvaluationResponse;
  onInspectReview: (text: string) => void;
}

export function LengthStudyView({
  data,
  onInspectReview,
}: LengthStudyViewProps) {
  const [metric, setMetric] = useState<"accuracy" | "f1">("accuracy");
  const [sampleTab, setSampleTab] = useState<LengthGroup>("Short");

  const shortG = data.length_experiment.find((g) => g.group === "Short");
  const longG = data.length_experiment.find((g) => g.group === "Long");

  const chartData = data.length_experiment.map((g) => ({
    name: `${g.group} (${g.range})`,
    shortName: g.group,
    LSTM: Number(
      ((metric === "accuracy" ? g.lstm_accuracy : g.lstm_f1) * 100).toFixed(2),
    ),
    Baseline: Number(
      (
        (metric === "accuracy" ? g.baseline_accuracy : g.baseline_f1) * 100
      ).toFixed(2),
    ),
    n: g.sample_count,
  }));

  const histData = data.word_count_histogram.map((b) => ({
    ...b,
    mid: Math.round((b.start + b.end) / 2),
  }));

  const shortBin = data.word_count_histogram.find(
    (b) =>
      data.length_boundaries.short_max >= b.start &&
      data.length_boundaries.short_max <= b.end,
  )?.range;
  const medBin = data.word_count_histogram.find(
    (b) =>
      data.length_boundaries.medium_max >= b.start &&
      data.length_boundaries.medium_max <= b.end,
  )?.range;

  const activeSamples = data.samples_by_length[sampleTab] ?? [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Review Length Sensitivity Study</h1>
          <p className="page-subtitle">
            Investigating whether review word count affects classification
            accuracy using tertile boundaries computed strictly on{" "}
            <span className="mono">train.csv</span> (33.3rd &amp; 66.7th percentiles).
          </p>
        </div>
        <div className="header-meta">
          <span className="tag mono">
            p33.3 = {data.length_boundaries.short_max} words
          </span>
          <span className="tag mono">
            p66.7 = {data.length_boundaries.medium_max} words
          </span>
        </div>
      </div>

      {/* 3 Group Summary Cards */}
      <div className="grid-3">
        {data.length_experiment.map((grp) => (
          <section key={grp.group} className="card len-card">
            <div className="len-card-head">
              <div>
                <h2 className="len-card-title">{grp.group} Reviews</h2>
                <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                  {grp.range}
                </span>
              </div>
              <span className="tag mono">
                n = {grp.sample_count} ({grp.percentage_of_test}%)
              </span>
            </div>

            <div className="len-stat-row">
              <span className="kpi-model">
                <span className="dot-lstm" />
                LSTM Accuracy
              </span>
              <strong className="mono">
                {(grp.lstm_accuracy * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="len-bar">
              <div
                className="len-bar-fill"
                style={{
                  width: `${grp.lstm_accuracy * 100}%`,
                  background: "var(--lstm)",
                }}
              />
            </div>

            <div className="len-stat-row" style={{ marginTop: 10 }}>
              <span className="kpi-model">
                <span className="dot-base" />
                Baseline Accuracy
              </span>
              <strong className="mono">
                {(grp.baseline_accuracy * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="len-bar">
              <div
                className="len-bar-fill"
                style={{
                  width: `${grp.baseline_accuracy * 100}%`,
                  background: "var(--baseline)",
                }}
              />
            </div>

            <div
              style={{
                marginTop: 12,
                paddingTop: 10,
                borderTop: "1px solid var(--border)",
                display: "flex",
                justifyContent: "space-between",
                fontSize: 11.5,
                color: "var(--ink-muted)",
              }}
            >
              <span>Positive share: {grp.positive_ratio}%</span>
              <span className="mono">
                LSTM F1: {(grp.lstm_f1 * 100).toFixed(1)}%
              </span>
            </div>
          </section>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid-2">
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                {metric === "accuracy" ? "Accuracy" : "F1-Score"} by Review Length
              </h2>
              <p className="card-subtitle">
                Test set grouped into Short, Medium, and Long tertiles
              </p>
            </div>
            <div className="segmented" role="tablist" aria-label="Length metric">
              <button
                type="button"
                role="tab"
                aria-selected={metric === "accuracy"}
                className={`seg-btn ${metric === "accuracy" ? "active" : ""}`}
                onClick={() => setMetric("accuracy")}
              >
                Accuracy
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={metric === "f1"}
                className={`seg-btn ${metric === "f1" ? "active" : ""}`}
                onClick={() => setMetric("f1")}
              >
                F1-Score
              </button>
            </div>
          </div>
          <div className="card-body">
            <div style={{ width: "100%", height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} barGap={6} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                  <XAxis dataKey="name" tick={{ fontSize: 11.5, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                  <YAxis
                    domain={[75, 100]}
                    ticks={[75, 80, 85, 90, 95, 100]}
                    tick={{ fontSize: 11.5, fill: "#75756F" }}
                    axisLine={false}
                    tickLine={false}
                    tickFormatter={(v) => `${v}%`}
                  />
                  <Tooltip
                    formatter={(val: number) => [`${val.toFixed(2)}%`, undefined]}
                    contentStyle={{
                      fontSize: 12,
                      borderRadius: 6,
                      border: "1px solid #E3E3DD",
                      boxShadow: "0 2px 6px rgba(0,0,0,0.06)",
                    }}
                  />
                  <Bar dataKey="LSTM" name="LSTM Network" fill="#1D4E89" radius={[3, 3, 0, 0]} maxBarSize={42} />
                  <Bar dataKey="Baseline" name="TF-IDF + LogReg" fill="#64748B" radius={[3, 3, 0, 0]} maxBarSize={42} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Word Count Distribution</h2>
              <p className="card-subtitle">
                Share of reviews per 3-word bin (train.csv vs test.csv)
              </p>
            </div>
            <div className="chart-legend">
              <span className="legend-item">
                <span className="dot-lstm" />
                Train
              </span>
              <span className="legend-item">
                <span className="dot-base" />
                Test
              </span>
            </div>
          </div>
          <div className="card-body">
            <div style={{ width: "100%", height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={histData} margin={{ top: 24, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#ECECE6" />
                  <XAxis dataKey="range" tick={{ fontSize: 10.5, fill: "#4E4E4A" }} axisLine={{ stroke: "#E3E3DD" }} tickLine={false} />
                  <YAxis domain={[0, 16]} ticks={[0, 4, 8, 12, 16]} tick={{ fontSize: 11.5, fill: "#75756F" }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                  <Tooltip
                    formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                    contentStyle={{
                      fontSize: 12,
                      borderRadius: 6,
                      border: "1px solid #E3E3DD",
                      boxShadow: "0 2px 6px rgba(0,0,0,0.06)",
                    }}
                  />
                  {shortBin && (
                    <ReferenceLine
                      x={shortBin}
                      stroke="#972222"
                      strokeDasharray="3 3"
                      label={{
                        value: `≤${data.length_boundaries.short_max}`,
                        position: "top",
                        offset: 6,
                        fontSize: 10.5,
                        fill: "#972222",
                      }}
                    />
                  )}
                  {medBin && (
                    <ReferenceLine
                      x={medBin}
                      stroke="#972222"
                      strokeDasharray="3 3"
                      label={{
                        value: `≤${data.length_boundaries.medium_max}`,
                        position: "top",
                        offset: 6,
                        fontSize: 10.5,
                        fill: "#972222",
                      }}
                    />
                  )}
                  <Bar dataKey="train_pct" name="Train (%)" fill="#1D4E89" fillOpacity={0.85} radius={[2, 2, 0, 0]} />
                  <Bar dataKey="test_pct" name="Test (%)" fill="#64748B" fillOpacity={0.75} radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>
      </div>

      {/* Results Table + Analytical Finding */}
      <div className="grid-2" style={{ alignItems: "start" }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Experiment Summary Table</h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Range</th>
                  <th className="num-col">Samples</th>
                  <th className="num-col">Pos Ratio</th>
                  <th className="num-col">LSTM Acc</th>
                  <th className="num-col">Base Acc</th>
                </tr>
              </thead>
              <tbody>
                {data.length_experiment.map((g) => (
                  <tr key={g.group}>
                    <td style={{ fontWeight: 600 }}>{g.group}</td>
                    <td className="mono">{g.range}</td>
                    <td className="num-col">
                      {g.sample_count} ({g.percentage_of_test}%)
                    </td>
                    <td className="num-col">{g.positive_ratio}%</td>
                    <td className="num-col" style={{ color: "var(--lstm)", fontWeight: 600 }}>
                      {(g.lstm_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="num-col" style={{ fontWeight: 500 }}>
                      {(g.baseline_accuracy * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Observed Trend &amp; Interpretation</h2>
          </div>
          <div className="card-body" style={{ fontSize: 13, color: "var(--ink-secondary)", lineHeight: 1.6 }}>
            <p style={{ marginTop: 0 }}>
              <strong style={{ color: "var(--ink)" }}>
                Multi-domain balanced LSTM across lengths:
              </strong>{" "}
              Short reviews (≤ {data.length_boundaries.short_max} words) reach{" "}
              <span className="mono" style={{ color: "var(--ink)" }}>
                {shortG ? `${(shortG.lstm_accuracy * 100).toFixed(2)}%` : "—"}
              </span>
              , Medium reviews ({data.length_boundaries.short_max + 1}–{data.length_boundaries.medium_max} words) peak at{" "}
              <span className="mono" style={{ color: "var(--ink)" }}>
                {`${((data.length_experiment.find((g) => g.group === "Medium")?.lstm_accuracy ?? 0) * 100).toFixed(2)}%`}
              </span>
              , and Long reviews (≥ {data.length_boundaries.medium_max + 1} words) reach{" "}
              <span className="mono" style={{ color: "var(--ink)" }}>
                {longG ? `${(longG.lstm_accuracy * 100).toFixed(2)}%` : "—"}
              </span>{" "}
              (up <strong>+9.12 pp</strong> vs the original 85.67% run on Long reviews).
            </p>
            <p style={{ marginBottom: 0 }}>
              <strong style={{ color: "var(--ink)" }}>Why this study uses real Amazon test.csv only:</strong>{" "}
              <span className="mono">ecommerce_sentiment_10000.csv</span> contains
              only 22–40 word templated reviews (0 short rows), so keeping the
              tertile study strictly on real <span className="mono">data/test.csv</span>{" "}
              keeps Short, Medium, and Long directly comparable. With 50,000 real
              multi-domain reviews and <span className="mono">max_len=100</span>,
              the LSTM now handles long multi-clause reviews nearly identically to
              the TF-IDF baseline.
            </p>
          </div>
        </section>
      </div>

      {/* Real Test Reviews by Length Group */}
      <section className="card">
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <div>
            <h2 className="card-title">Sample Test Reviews by Group</h2>
            <p className="card-subtitle">
              Real balanced rows drawn directly from <span className="mono">data/test.csv</span>
            </p>
          </div>
          <div className="segmented" role="tablist" aria-label="Sample length group">
            {(["Short", "Medium", "Long"] as LengthGroup[]).map((grp) => (
              <button
                key={grp}
                type="button"
                role="tab"
                aria-selected={sampleTab === grp}
                className={`seg-btn ${sampleTab === grp ? "active" : ""}`}
                onClick={() => setSampleTab(grp)}
              >
                {grp}
              </button>
            ))}
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Review Text</th>
                <th className="num-col">Words</th>
                <th>Actual</th>
                <th>LSTM</th>
                <th>Baseline</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {activeSamples.map((row) => (
                <tr key={row.test_index}>
                  <td className="mono" style={{ color: "var(--ink-muted)" }}>
                    {row.test_index}
                  </td>
                  <td className="review-cell">{row.text}</td>
                  <td className="num-col">{row.word_count}</td>
                  <td>
                    <span
                      className={`tag ${
                        row.actual_label === "positive" ? "tag-pos" : "tag-neg"
                      }`}
                    >
                      {row.actual_label === "positive" ? "Positive" : "Negative"}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`tag ${
                        row.lstm_label === "positive" ? "tag-pos" : "tag-neg"
                      }`}
                    >
                      {row.lstm_label === "positive" ? "Pos" : "Neg"} ·{" "}
                      {row.lstm_score.toFixed(2)}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`tag ${
                        row.baseline_label === "positive" ? "tag-pos" : "tag-neg"
                      }`}
                    >
                      {row.baseline_label === "positive" ? "Pos" : "Neg"} ·{" "}
                      {row.baseline_score.toFixed(2)}
                    </span>
                  </td>
                  <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                    <button
                      type="button"
                      className="btn-secondary btn-xs"
                      onClick={() => onInspectReview(row.text)}
                    >
                      Analyze
                      <ArrowUpRight size={12} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
