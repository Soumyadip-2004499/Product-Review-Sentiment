export type SentimentLabel = "positive" | "negative";
export type ExtendedSentimentLabel = SentimentLabel | "neutral" | "mixed";
export type ModelMode = "lstm" | "baseline" | "transformer" | "both" | "all";
export type LengthGroup = "Short" | "Medium" | "Long";
export type ViewKey = "analyze" | "evaluation" | "length" | "methodology";

export interface HealthResponse {
  status: string;
  engine: string;
  has_transformer?: boolean;
  dataset: string;
  max_len: number;
  tokenizer_vocab_size: number;
  tfidf_features: number;
  length_boundaries: {
    short_max: number;
    medium_max: number;
  };
}

export interface PresetReview {
  id: string;
  title: string;
  category: "positive" | "negative" | "mixed";
  source: string;
  expected_label: SentimentLabel | null;
  note: string;
  text: string;
  word_count: number;
  length_group: LengthGroup;
  length_range: string;
}

export interface TokenDetail {
  token: string;
  id: number;
  in_vocab: boolean;
  is_negation: boolean;
  kept_in_window: boolean;
}

export interface LstmPrediction {
  model_name: string;
  label: SentimentLabel;
  score: number;
  confidence: number;
  threshold: number;
  oov_count: number;
  total_tokens: number;
  pad_count: number;
  truncated_count: number;
  latency_ms: number;
  tokens: TokenDetail[];
}

export interface BaselineFeature {
  term: string;
  tfidf: number;
  weight: number;
  contribution: number;
}

export interface BaselinePrediction {
  model_name: string;
  label: SentimentLabel;
  score: number;
  confidence: number;
  threshold: number;
  intercept: number;
  active_features: number;
  top_features: BaselineFeature[];
  latency_ms: number;
}

export interface TransformerPrediction {
  model_name: string;
  label: SentimentLabel;
  score: number;
  confidence: number;
  threshold: number;
  entail_praise: number;
  entail_criticize: number;
  pos_hypothesis: string;
  neg_hypothesis: string;
  nuance_note: string | null;
  latency_ms: number;
}

export interface PredictResponse {
  mode: ModelMode;
  raw_text: string;
  cleaned_text: string;
  contractions_expanded: boolean;
  negations_preserved: string[];
  word_count: number;
  cleaned_token_count: number;
  length_group: LengthGroup;
  length_range: string;
  bucket_context: {
    lstm_accuracy?: number;
    baseline_accuracy?: number;
    sample_count?: number;
  };
  max_len: number;
  lstm: LstmPrediction | null;
  baseline: BaselinePrediction | null;
  transformer: TransformerPrediction | null;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: ConfusionMatrix;
}

export interface LengthGroupResult {
  group: LengthGroup;
  range: string;
  sample_count: number;
  percentage_of_test: number;
  positive_ratio: number;
  lstm_accuracy: number;
  baseline_accuracy: number;
  lstm_f1: number;
  baseline_f1: number;
  lstm_cm: ConfusionMatrix;
  baseline_cm: ConfusionMatrix;
}

export interface SampleRow {
  test_index: number;
  text: string;
  word_count: number;
  length_group: LengthGroup;
  actual_label: SentimentLabel;
  lstm_label: SentimentLabel;
  lstm_score: number;
  baseline_label: SentimentLabel;
  baseline_score: number;
}

export interface ErrorCase extends SampleRow {
  lstm_correct: boolean;
  baseline_correct: boolean;
  models_agree: boolean;
}

export interface ScoreBin {
  bin: string;
  low: number;
  high: number;
  total: number;
  actual_positive: number;
  actual_negative: number;
}

export interface WordCountBin {
  range: string;
  start: number;
  end: number;
  train_count: number;
  test_count: number;
  train_pct: number;
  test_pct: number;
}

export interface ArchitectureLayer {
  name: string;
  type: string;
  output_shape: string;
  params: number;
}

export interface SplitEvaluation {
  label: string;
  models: {
    lstm: ModelMetrics;
    baseline: ModelMetrics;
  };
  agreement: {
    agreement_rate: number;
    both_correct: number;
    both_wrong: number;
    only_lstm_correct: number;
    only_baseline_correct: number;
    total_test: number;
  };
  score_distribution: {
    lstm: ScoreBin[];
    baseline: ScoreBin[];
  };
}

export interface StressCase {
  text: string;
  category: "easy" | "negation" | "tough" | "multi_domain" | "chatgpt";
  expected_label: SentimentLabel;
  lstm_label: SentimentLabel;
  lstm_score: number;
  lstm_correct: boolean;
  baseline_label: SentimentLabel;
  baseline_score: number;
  baseline_correct: boolean;
  transformer_label?: SentimentLabel | null;
  transformer_score?: number | null;
  transformer_correct?: boolean | null;
}

export interface AdversarialCase {
  text: string;
  category: "tricky_pos" | "tricky_neg" | "extreme";
  expected_label: ExtendedSentimentLabel;
  lstm_label: SentimentLabel;
  lstm_score: number;
  lstm_correct: boolean | null;
  baseline_label: SentimentLabel;
  baseline_score: number;
  baseline_correct: boolean | null;
  transformer_label?: SentimentLabel | null;
  transformer_score?: number | null;
  transformer_correct?: boolean | null;
  entail_praise?: number | null;
  entail_criticize?: number | null;
}

export interface FitDiagnostics {
  best_epoch: number;
  epochs_run: number;
  train_acc: number;
  val_acc: number;
  train_loss: number;
  val_loss: number;
  acc_gap_pp: number;
  previous_acc_gap_pp: number;
  previous_val_loss: number;
}

export interface EvaluationResponse {
  models: {
    lstm: ModelMetrics;
    baseline: ModelMetrics;
  };
  agreement: {
    agreement_rate: number;
    both_correct: number;
    both_wrong: number;
    only_lstm_correct: number;
    only_baseline_correct: number;
    total_test: number;
  };
  splits?: {
    amazon: SplitEvaluation;
    ecommerce?: SplitEvaluation;
    polarity?: SplitEvaluation;
    combined?: SplitEvaluation;
    user_eval?: SplitEvaluation;
  };
  has_transformer?: boolean;
  transformer_name?: string;
  transformer_samples?: {
    amazon_200: number;
    ecommerce_100: number;
    user_eval_400?: number;
    user_ml_errors_112?: number;
  };
  user_eval_diagnostics?: {
    total_rows: number;
    unique_cleaned_words: number;
    overlap_with_train: number;
    ml_union_errors: number;
    lstm_errors: number;
    baseline_errors: number;
    nli_on_ml_errors?: number | null;
    nli_sample_400?: number | null;
    phrase_breakdown: {
      phrase: string;
      expected: string;
      count: number;
      lstm_errors: number;
      baseline_errors: number;
    }[];
    quality_anomalies: {
      issue: string;
      count: number;
    }[];
    error_rows: {
      index: number;
      text: string;
      expected_label: SentimentLabel;
      lstm_label: SentimentLabel;
      lstm_score: number;
      lstm_correct: boolean;
      baseline_label: SentimentLabel;
      baseline_score: number;
      baseline_correct: boolean;
    }[];
  } | null;
  fit_diagnostics?: FitDiagnostics | null;
  baseline_train_accuracy?: number | null;
  length_boundaries: {
    short_max: number;
    medium_max: number;
  };
  length_experiment: LengthGroupResult[];
  samples_by_length: Record<LengthGroup, SampleRow[]>;
  word_count_histogram: WordCountBin[];
  score_distribution: {
    lstm: ScoreBin[];
    baseline: ScoreBin[];
  };
  error_cases: ErrorCase[];
  error_summary: {
    lstm_errors_total: number;
    baseline_errors_total: number;
    disagreements_total: number;
  };
  stress_suite?: {
    total: number;
    lstm_correct: number;
    baseline_correct: number;
    transformer_correct?: number | null;
    cases: StressCase[];
  };
  adversarial_suite?: {
    total: number;
    binary_total: number;
    lstm_correct: number;
    baseline_correct: number;
    transformer_correct?: number | null;
    cases: AdversarialCase[];
  };
  training_history?: {
    loss: number[];
    val_loss: number[];
    accuracy: number[];
    val_accuracy: number[];
  } | null;
  dataset: {
    name: string;
    train_rows: number;
    test_rows: number;
    ecommerce_train_rows?: number;
    ecommerce_test_rows?: number;
    polarity_train_rows?: number;
    polarity_test_rows?: number;
    ecommerce_weight?: number;
    total_train_rows?: number;
    total_test_rows?: number;
    train_nulls: number;
    test_nulls: number;
    train_duplicates: number;
    test_duplicates: number;
    train_positive: number;
    train_negative: number;
    test_positive: number;
    test_negative: number;
    ec_train_positive?: number;
    ec_train_negative?: number;
    ec_test_positive?: number;
    ec_test_negative?: number;
    train_unique_words: number;
    ec_unique_words?: number;
    train_wc_stats: {
      min: number;
      max: number;
      mean: number;
      median: number;
      std: number;
      p33: number;
      p66: number;
      p95: number;
    };
    class_weights: {
      negative: number;
      positive: number;
    };
  };
  architecture: {
    engine: string;
    model_name: string;
    layers: ArchitectureLayer[];
    total_params: number;
    max_len: number;
    padding: string;
    truncating: string;
    max_words_cap: number;
    tokenizer_vocab_size: number;
    embedding_vocab_size: number;
    embedding_dim: number;
    lstm_units: number;
    tfidf_features: number;
    tfidf_ngram_range: string;
    baseline_classifier: string;
  };
  has_evaluation_plot: boolean;
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  presetTitle?: string;
  result: PredictResponse;
}
