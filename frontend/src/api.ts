import type {
  EvaluationResponse,
  HealthResponse,
  ModelMode,
  PredictResponse,
  PresetReview,
} from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    return data.detail || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json() as Promise<HealthResponse>;
}

export async function fetchPresets(): Promise<PresetReview[]> {
  const res = await fetch("/api/presets");
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { presets: PresetReview[] };
  return data.presets;
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch("/api/evaluation");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json() as Promise<EvaluationResponse>;
}

export async function predictSentiment(
  text: string,
  model: ModelMode,
): Promise<PredictResponse> {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json() as Promise<PredictResponse>;
}
