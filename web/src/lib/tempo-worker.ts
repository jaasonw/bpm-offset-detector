// Runs tempo-wasm analysis off the main thread so the UI stays responsive.

import type { AnalyzeOptions, AnalyzeResult, TempoSectionOut } from "./tempo-wasm";

interface WasmExports {
  default: (wasmUrl: string) => Promise<unknown>;
  analyze: (samples: Float32Array, sampleRate: number, opts: unknown) => AnalyzeResult;
  analyze_sections: (
    samples: Float32Array,
    sampleRate: number,
    opts: unknown,
  ) => TempoSectionOut[];
}

type WorkerRequest =
  | {
      id: number;
      cmd: "analyze";
      samples: Float32Array;
      sampleRate: number;
      opts: AnalyzeOptions;
    }
  | {
      id: number;
      cmd: "analyzeSections";
      samples: Float32Array;
      sampleRate: number;
      opts: AnalyzeOptions;
    };

let modulePromise: Promise<WasmExports> | null = null;
const wasmGlueUrl = "/wasm/tempo_wasm.js";

function loadWasm(): Promise<WasmExports> {
  if (!modulePromise) {
    modulePromise = (async () => {
      const mod = (await import(/* webpackIgnore: true */ wasmGlueUrl)) as WasmExports;
      await mod.default("/wasm/tempo_wasm_bg.wasm");
      return mod;
    })();
  }
  return modulePromise;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    const mod = await loadWasm();
    const result =
      msg.cmd === "analyze"
        ? mod.analyze(msg.samples, msg.sampleRate, msg.opts)
        : mod.analyze_sections(msg.samples, msg.sampleRate, msg.opts);
    self.postMessage({ id: msg.id, ok: true, result });
  } catch (e) {
    self.postMessage({
      id: msg.id,
      ok: false,
      error: e instanceof Error ? e.message : String(e),
    });
  }
};
