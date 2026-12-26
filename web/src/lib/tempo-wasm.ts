// Dispatches tempo-wasm calls to a dedicated Web Worker so analysis never
// blocks the main UI thread.

export interface TempoCandidate {
  bpm: number;
  offset: number;
  fitness: number;
}

export interface MeterEstimateOut {
  timeSignature: string;
  confidence: number;
  ambiguous: boolean;
  experimental: boolean;
}

export interface AnalyzeResult {
  results: TempoCandidate[];
  meterEstimate: MeterEstimateOut | null;
}

export interface TempoSectionOut {
  start: number;
  end: number;
  steady: boolean;
  results: TempoCandidate[];
  meterEstimate: MeterEstimateOut | null;
}

export interface AnalyzeOptions {
  minBpm?: number;
  maxBpm?: number;
  subharmonicPreference?: boolean;
}

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, PendingCall>();

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL("./tempo-worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (
      e: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string }>,
    ) => {
      const entry = pending.get(e.data.id);
      if (!entry) return;
      pending.delete(e.data.id);
      if (e.data.ok) {
        entry.resolve(e.data.result);
      } else {
        entry.reject(new Error(e.data.error ?? "WASM worker error"));
      }
    };
    worker.onerror = (err) => {
      const error = new Error(err.message || "WASM worker failed");
      for (const entry of pending.values()) entry.reject(error);
      pending.clear();
      worker?.terminate();
      worker = null;
    };
  }
  return worker;
}

function callWorker<T>(
  cmd: "analyze" | "analyzeSections",
  samples: Float32Array,
  sampleRate: number,
  opts: AnalyzeOptions,
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const id = nextId++;
    pending.set(id, {
      resolve: resolve as (v: unknown) => void,
      reject,
    });
    // Pass a copy of the slice so the caller's Float32Array stays intact for
    // WaveformView, and transfer that copy's buffer zero-copy to the worker.
    const copy = new Float32Array(samples);
    getWorker().postMessage({ id, cmd, samples: copy, sampleRate, opts }, [copy.buffer]);
  });
}

export function analyzeAudio(
  samples: Float32Array,
  sampleRate: number,
  opts: AnalyzeOptions = {},
): Promise<AnalyzeResult> {
  return callWorker<AnalyzeResult>("analyze", samples, sampleRate, opts);
}

export function analyzeSections(
  samples: Float32Array,
  sampleRate: number,
  opts: AnalyzeOptions = {},
): Promise<TempoSectionOut[]> {
  return callWorker<TempoSectionOut[]>("analyzeSections", samples, sampleRate, opts);
}
