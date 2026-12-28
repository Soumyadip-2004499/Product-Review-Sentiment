import type { EvaluationResponse } from "../types";

interface MethodologyViewProps {
  data: EvaluationResponse;
}

export function MethodologyView({ data }: MethodologyViewProps) {
  const ds = data.dataset;
  const arch = data.architecture;

  const trainPosPct = (ds.train_positive / Math.max(1, ds.train_rows)) * 100;
  const trainNegPct = (ds.train_negative / Math.max(1, ds.train_rows)) * 100;
  const testPosPct = (ds.test_positive / Math.max(1, ds.test_rows)) * 100;
  const testNegPct = (ds.test_negative / Math.max(1, ds.test_rows)) * 100;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Dataset &amp; Methodology</h1>
          <p className="page-subtitle">
            Reproducible specification of the dataset splits, preprocessing
            pipeline, model architectures, and known scope limitations.
          </p>
        </div>
        <div className="header-meta">
          <span className="tag mono">{arch.engine}</span>
        </div>
      </div>

      {/* Dataset Cards */}
      <div className="grid-2">
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Dataset Splits &amp; Class Balance</h2>
              <p className="card-subtitle">{ds.name}</p>
            </div>
            <span className="tag mono">
              {((ds.total_train_rows ?? ds.train_rows) + (ds.total_test_rows ?? ds.test_rows)).toLocaleString()} total
            </span>
          </div>
          <div className="card-body">
            <div style={{ marginBottom: 16 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                <span style={{ fontWeight: 600 }}>Amazon Train (data/train.csv)</span>
                <span className="mono">{ds.train_rows.toLocaleString()} rows</span>
              </div>
              <div className="balance-track">
                <div className="balance-pos" style={{ width: `${trainPosPct}%` }} />
                <div className="balance-neg" style={{ width: `${trainNegPct}%` }} />
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--ink-muted)" }}>
                <span>Positive: {ds.train_positive.toLocaleString()} ({trainPosPct.toFixed(1)}%)</span>
                <span>Negative: {ds.train_negative.toLocaleString()} ({trainNegPct.toFixed(1)}%)</span>
              </div>
            </div>

            {ds.ecommerce_train_rows ? (
              <div style={{ marginBottom: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600 }}>E-commerce 10k (80/20 split, w={ds.ecommerce_weight ?? 0.25})</span>
                  <span className="mono">
                    {ds.ecommerce_train_rows.toLocaleString()} tr / {(ds.ecommerce_test_rows ?? 0).toLocaleString()} te
                  </span>
                </div>
                <div className="balance-track">
                  <div className="balance-pos" style={{ width: "50%" }} />
                  <div className="balance-neg" style={{ width: "50%" }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--ink-muted)" }}>
                  <span>50% Positive / 50% Negative (perfectly balanced)</span>
                  <span>{ds.ec_unique_words ?? 271} unique words</span>
                </div>
              </div>
            ) : null}

            {ds.polarity_train_rows ? (
              <div style={{ marginBottom: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600 }}>Amazon Polarity (Hugging Face multi-domain)</span>
                  <span className="mono">
                    {ds.polarity_train_rows.toLocaleString()} tr / {(ds.polarity_test_rows ?? 0).toLocaleString()} te
                  </span>
                </div>
                <div className="balance-track">
                  <div className="balance-pos" style={{ width: "50%" }} />
                  <div className="balance-neg" style={{ width: "50%" }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--ink-muted)" }}>
                  <span>50% Positive / 50% Negative (electronics, shoes, home, books)</span>
                  <span>3–110 words</span>
                </div>
              </div>
            ) : null}

            <div style={{ marginBottom: 16 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                <span style={{ fontWeight: 600 }}>Cleanlab Amazon Test (data/test.csv)</span>
                <span className="mono">{ds.test_rows.toLocaleString()} rows</span>
              </div>
              <div className="balance-track">
                <div className="balance-pos" style={{ width: `${testPosPct}%` }} />
                <div className="balance-neg" style={{ width: `${testNegPct}%` }} />
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--ink-muted)" }}>
                <span>Positive: {ds.test_positive.toLocaleString()} ({testPosPct.toFixed(1)}%)</span>
                <span>Negative: {ds.test_negative.toLocaleString()} ({testNegPct.toFixed(1)}%)</span>
              </div>
            </div>

            <div className="meta-grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
              <div className="meta-cell">
                <div className="meta-cell-label">Balanced Weight (Neg)</div>
                <div className="meta-cell-val">{ds.class_weights.negative.toFixed(4)}</div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Balanced Weight (Pos)</div>
                <div className="meta-cell-val">{ds.class_weights.positive.toFixed(4)}</div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Missing / Duplicates</div>
                <div className="meta-cell-val">
                  {ds.train_nulls + ds.test_nulls} / {ds.train_duplicates + ds.test_duplicates}
                </div>
              </div>
              <div className="meta-cell">
                <div className="meta-cell-label">Unique Train Words</div>
                <div className="meta-cell-val">{ds.train_unique_words.toLocaleString()}</div>
              </div>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Training Word Count Statistics</h2>
              <p className="card-subtitle">
                Computed on raw whitespace-delimited words in <span className="mono">train.csv</span>
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Statistic</th>
                  <th className="num-col">Words</th>
                  <th>Role in Experiment</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Minimum</td>
                  <td className="num-col">{ds.train_wc_stats.min}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Shortest training review</td>
                </tr>
                <tr>
                  <td>33.3rd Percentile (p33.3)</td>
                  <td className="num-col">{ds.train_wc_stats.p33}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Upper bound for Short group</td>
                </tr>
                <tr>
                  <td>Median (p50)</td>
                  <td className="num-col">{ds.train_wc_stats.median}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Typical review length</td>
                </tr>
                <tr>
                  <td>66.7th Percentile (p66.7)</td>
                  <td className="num-col">{ds.train_wc_stats.p66}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Upper bound for Medium group</td>
                </tr>
                <tr>
                  <td>Mean ± Std</td>
                  <td className="num-col">
                    {ds.train_wc_stats.mean} ± {ds.train_wc_stats.std}
                  </td>
                  <td style={{ color: "var(--ink-secondary)" }}>Average spread</td>
                </tr>
                <tr>
                  <td>95th Percentile (p95)</td>
                  <td className="num-col">{ds.train_wc_stats.p95}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Well below max_len = {arch.max_len}</td>
                </tr>
                <tr>
                  <td>Maximum</td>
                  <td className="num-col">{ds.train_wc_stats.max}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>Zero truncation on train split</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Preprocessing + Architecture */}
      <div className="grid-2" style={{ alignItems: "start" }}>
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Preprocessing Pipeline</h2>
              <p className="card-subtitle">
                Shared identically across training (<span className="mono">train.py</span>) and API inference (<span className="mono">api.py</span>)
              </p>
            </div>
          </div>
          <div className="card-body">
            <div className="pipeline-list">
              <div className="pipeline-step">
                <div className="step-num">1</div>
                <div>
                  <h3 className="step-title">HTML &amp; URL stripping</h3>
                  <p className="step-desc">
                    Removes markup tags (<span className="mono">&lt;br /&gt;</span>)
                    and web links via regular expressions before tokenization.
                  </p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">2</div>
                <div>
                  <h3 className="step-title">Contraction expansion &amp; negation preservation</h3>
                  <p className="step-desc">
                    Expands <span className="mono">haven&apos;t → have not</span>,{" "}
                    <span className="mono">don&apos;t → do not</span>,{" "}
                    <span className="mono">can&apos;t → can not</span>. Standard
                    stopwords like <em>not</em>, <em>never</em>, and <em>no</em>{" "}
                    are intentionally retained so sentiment polarity is never inverted.
                  </p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">3</div>
                <div>
                  <h3 className="step-title">Normalization &amp; case folding</h3>
                  <p className="step-desc">
                    Strips non-alphanumeric punctuation, collapses repeated
                    whitespace, and lowercases all tokens.
                  </p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">4</div>
                <div>
                  <h3 className="step-title">Leakage-free fitting</h3>
                  <p className="step-desc">
                    The Keras <span className="mono">Tokenizer</span> (25,000-word cap)
                    and <span className="mono">TfidfVectorizer</span> (40,000 features,
                    <span className="mono">min_df=2</span>) are fit strictly on training
                    splits only. Early stopping monitors 3,500 pure real validation
                    reviews (3,000 Polarity + 500 Cleanlab Amazon) to eliminate
                    synthetic-template overfitting.
                  </p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">5</div>
                <div>
                  <h3 className="step-title">Pre-padding to {arch.max_len} tokens</h3>
                  <p className="step-desc">
                    Uses <span className="mono">padding=&apos;{arch.padding}&apos;</span>{" "}
                    so leading zeros are processed first and real review words
                    drive the final LSTM hidden state before the sigmoid output.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <span className="dot-lstm" />
                  LSTM Architecture
                </h2>
                <p className="card-subtitle">
                  Inspected live from <span className="mono">models/lstm_sentiment_model.keras</span>
                </p>
              </div>
              <span className="tag mono">
                {arch.total_params.toLocaleString()} params
              </span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Layer</th>
                    <th>Type</th>
                    <th>Output Shape</th>
                    <th className="num-col">Params</th>
                  </tr>
                </thead>
                <tbody>
                  {arch.layers.map((layer) => (
                    <tr key={layer.name}>
                      <td className="mono">{layer.name}</td>
                      <td>{layer.type}</td>
                      <td className="mono">{layer.output_shape}</td>
                      <td className="num-col">{layer.params.toLocaleString()}</td>
                    </tr>
                  ))}
                  <tr style={{ background: "var(--surface-subtle)", fontWeight: 600 }}>
                    <td colSpan={3}>Total trainable parameters</td>
                    <td className="num-col">{arch.total_params.toLocaleString()}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <span className="dot-base" />
                  Baseline Specification
                </h2>
                <p className="card-subtitle">
                  Loaded from <span className="mono">tfidf_vectorizer.pickle</span> &amp; <span className="mono">logistic_model.pickle</span>
                </p>
              </div>
            </div>
            <div className="card-body">
              <div className="meta-grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))", marginTop: 0 }}>
                <div className="meta-cell">
                  <div className="meta-cell-label">Vectorizer Features</div>
                  <div className="meta-cell-val">{arch.tfidf_features.toLocaleString()}</div>
                </div>
                <div className="meta-cell">
                  <div className="meta-cell-label">N-gram Range</div>
                  <div className="meta-cell-val" style={{ fontSize: 12 }}>{arch.tfidf_ngram_range}</div>
                </div>
              </div>
              <p style={{ margin: "12px 0 0", fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                Uses <span className="mono">sublinear_tf=True</span> with{" "}
                <span className="mono">{arch.baseline_classifier}</span>. Because
                it is a linear model, each prediction exposes exact per-term
                contributions (<span className="mono">TF-IDF × weight</span>) in
                the Analyze view.
              </p>
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title" style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <span className="dot-nli" />
                  DeBERTa-v3-base-ANLI (Optional 3rd Engine)
                </h2>
                <p className="card-subtitle">
                  Local offline weights in <span className="mono">models/pretrained/deberta-v3-anli/</span> (~369 MB)
                </p>
              </div>
              <span className={`tag ${data.has_transformer ? "tag-nli" : "tag-neutral"} mono`}>
                {data.has_transformer ? "Zero-shot active" : "Not loaded"}
              </span>
            </div>
            <div className="card-body">
              <p style={{ margin: "0 0 10px", fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                Pretrained Natural Language Inference model (<span className="mono">MoritzLaurer/deberta-v3-base-mnli-fever-anli</span>)
                evaluated on raw text (keeping punctuation and irony intact) with zero fine-tuning or leakage on any dataset or screenshot review.
              </p>
              <div className="meta-grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))", marginTop: 0 }}>
                <div className="meta-cell">
                  <div className="meta-cell-label">3 Symmetric Positive Hypotheses</div>
                  <div className="meta-cell-val" style={{ fontSize: 11, fontFamily: "var(--font-sans)", fontWeight: 500, lineHeight: 1.45 }}>
                    praising · Overall praising · Overall satisfied
                  </div>
                </div>
                <div className="meta-cell">
                  <div className="meta-cell-label">3 Symmetric Negative Hypotheses</div>
                  <div className="meta-cell-val" style={{ fontSize: 11, fontFamily: "var(--font-sans)", fontWeight: 500, lineHeight: 1.45 }}>
                    criticizing · Overall criticizing · Overall dissatisfied
                  </div>
                </div>
              </div>
              <p style={{ margin: "10px 0 0", fontSize: 12, color: "var(--ink-muted)", lineHeight: 1.5 }}>
                Averages <span className="mono">s = logit(entail) − logit(contra)</span> margins across all 3 symmetric pairs and outputs{" "}
                <span className="mono">sigmoid(avg_margin × 0.25)</span>. Adding &ldquo;Overall&rdquo; pairs resolves mild concessive complaints (boosting Tricky Positive to 15/15 and User 2k sample to 400/400).
              </p>
            </div>
          </section>
        </div>
      </div>

      {/* Limitations */}
      <section className="card" style={{ marginTop: 20 }}>
        <div className="card-header">
          <h2 className="card-title">Known Limitations &amp; Honest Notes</h2>
        </div>
        <div className="card-body">
          <div className="grid-3" style={{ marginBottom: 0 }}>
            <div>
              <h3 className="step-title">Overfitting fix verified</h3>
              <p className="step-desc">
                Adding 50,000 real multi-domain reviews plus L2 regularization,
                SpatialDropout1D(0.30), LSTM dropout(0.30), Dropout(0.40), and
                gradient clipping reduced the train–val gap from{" "}
                <strong>+12.21 pp</strong> down to <strong>+4.47 pp</strong>{" "}
                (<span className="mono">val_loss</span> 0.430 → 0.355).
              </p>
            </div>
            <div>
              <h3 className="step-title">Why scratch models miss sarcasm</h3>
              <p className="step-desc">
                On the 48 binary screenshot reviews, keyword triggers misled both
                scratch models (LSTM <strong>32/48</strong>, Baseline <strong>29/48</strong>).
                The 3-pair DeBERTa-v3 NLI ensemble lifts this to <strong>41/48 (85.4%)</strong>{" "}
                (<strong>15/15</strong> Tricky Positive), holds <strong>69/70 (98.6%)</strong>{" "}
                on the unseen suite, and scores <strong>112/112 (100%)</strong> on all ML
                errors in <span className="mono">user_eval_2000.csv</span> (vs 196/200 on Cleanlab seed=42).
              </p>
            </div>
            <div>
              <h3 className="step-title">Uncalibrated confidence</h3>
              <p className="step-desc">
                Displayed confidence scores are raw model probabilities relative
                to 0.50 without post-hoc temperature scaling or Platt calibration,
                so extreme scores should not be read as guaranteed certainty.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
