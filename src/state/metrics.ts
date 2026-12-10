/** Inference metrics collected in this browser. Everything here is measured. */

import { idbGet, idbPut } from '../engine/cache';

export interface SessionMetrics {
  requests: number;
  generatedTokens: number;
  lastTokensPerSecond: number | null;
  lastPromptTokens: number | null;
  lastBackend: string | null;
  lastGenerationAt: number | null;
  speedHistory: number[];
}

const KEY = 'session-metrics';

export const EMPTY_METRICS: SessionMetrics = {
  requests: 0,
  generatedTokens: 0,
  lastTokensPerSecond: null,
  lastPromptTokens: null,
  lastBackend: null,
  lastGenerationAt: null,
  speedHistory: [],
};

export async function loadMetrics(): Promise<SessionMetrics> {
  try {
    const stored = await idbGet<SessionMetrics>('settings', KEY);
    return stored ?? { ...EMPTY_METRICS };
  } catch {
    return { ...EMPTY_METRICS };
  }
}

export async function saveMetrics(metrics: SessionMetrics): Promise<void> {
  // Metrics are a convenience. A locked store must not fail a generation.
  try {
    await idbPut('settings', KEY, metrics);
  } catch {
    // Kept in memory for this session.
  }
}

export function averageSpeed(metrics: SessionMetrics): number | null {
  if (!metrics.speedHistory.length) return null;
  return metrics.speedHistory.reduce((a, b) => a + b, 0) / metrics.speedHistory.length;
}
