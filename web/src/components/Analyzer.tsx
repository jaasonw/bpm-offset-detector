"use client";

import { useCallback, useEffect, useId, useRef, useState, type DragEvent } from "react";
import { decodeToMono, type DecodedAudio } from "@/lib/decode-audio";
import {
  analyzeAudio,
  analyzeSections,
  type AnalyzeResult,
  type TempoSectionOut,
} from "@/lib/tempo-wasm";
import WaveformView, { type AnalysisRange } from "@/components/WaveformView";
import { loadSavedOptions, persistOption } from "@/lib/options-storage";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const DEFAULT_ANALYSIS_SECONDS = 60;

function formatOffset(seconds: number): string {
  return `${Math.round(seconds * 1000)}ms`;
}

function formatCandidateLabel(
  r: { bpm: number; fitness: number },
  index: number,
  all: readonly { bpm: number; fitness: number }[],
): string {
  if (index > 0) {
    const base = all[0]?.bpm ?? 0;
    if (base > 0) {
      const ratio = r.bpm / base;
      if (Math.abs(ratio - 2 / 3) < 0.03) return "Compound (2/3×)";
      if (Math.abs(ratio - 1.5) < 0.04) return "Compound (3/2×)";
    }
  }
  const maxFit = all.reduce((m, item) => Math.max(m, item.fitness), 0);
  const pct =
    maxFit > 100.5
      ? Math.round((Math.max(0, r.fitness) / maxFit) * 100)
      : Math.round(Math.max(0, Math.min(100, r.fitness)));
  const level = pct >= 75 ? "High" : pct >= 45 ? "Medium" : "Low";
  return `${level} (${pct}%)`;
}

function formatShortTime(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function wrapOffset(songOffsetSeconds: number, bpm: number): number {
  if (bpm <= 0) return songOffsetSeconds;
  const interval = 60 / bpm;
  return ((songOffsetSeconds % interval) + interval) % interval;
}

export default function Analyzer() {
  const [minBpm, setMinBpm] = useState(40);
  const [maxBpm, setMaxBpm] = useState(260);
  const [minBpmInput, setMinBpmInput] = useState(() => String(minBpm));
  const [maxBpmInput, setMaxBpmInput] = useState(() => String(maxBpm));
  const [status, setStatus] = useState<"idle" | "decoding" | "analyzing" | "done" | "error">(
    "idle",
  );
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResult | null>(null);
  const [sections, setSections] = useState<TempoSectionOut[]>([]);
  const [activeSectionIndex, setActiveSectionIndex] = useState<number | null>(null);
  const [decoded, setDecoded] = useState<DecodedAudio | null>(null);
  const [analysisRange, setAnalysisRange] = useState<AnalysisRange>({ start: 0, end: 60 });
  const [selectedIndex, setSelectedIndex] = useState(0);
  // Bumped per newly loaded file so WaveformView remounts for a new song,
  // but stays mounted (preserving playback/zoom) when only the analysis range moves.
  const [fileId, setFileId] = useState(0);
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const fieldId = useId();

  useEffect(() => {
    const saved = loadSavedOptions();
    /* eslint-disable react-hooks/set-state-in-effect */
    if (typeof saved.minBpm === "number") {
      setMinBpm(saved.minBpm);
      setMinBpmInput(String(saved.minBpm));
    }
    if (typeof saved.maxBpm === "number") {
      setMaxBpm(saved.maxBpm);
      setMaxBpmInput(String(saved.maxBpm));
    }
    /* eslint-enable react-hooks/set-state-in-effect */
  }, []);

  const commitOptions = useCallback(() => {
    const commit = (
      raw: string,
      current: number,
      setNum: (v: number) => void,
      setStr: (v: string) => void,
      key: "minBpm" | "maxBpm",
    ) => {
      const parsed = parseFloat(raw);
      const next = Number.isFinite(parsed) ? parsed : current;
      setNum(next);
      setStr(String(next));
      persistOption(key, next);
      return next;
    };
    return {
      minBpm: commit(minBpmInput, minBpm, setMinBpm, setMinBpmInput, "minBpm"),
      maxBpm: commit(maxBpmInput, maxBpm, setMaxBpm, setMaxBpmInput, "maxBpm"),
    };
  }, [minBpmInput, maxBpmInput, minBpm, maxBpm]);

  const analyzeRange = useCallback(
    async (
      audio: DecodedAudio,
      range: AnalysisRange,
      opts?: { minBpm: number; maxBpm: number },
    ) => {
      const { minBpm: mn, maxBpm: mx } = opts ?? { minBpm, maxBpm };
      setError(null);
      setStatus("analyzing");
      try {
        const startSample = Math.max(0, Math.floor(range.start * audio.sampleRate));
        const endSample = Math.min(
          audio.samples.length,
          Math.ceil(range.end * audio.sampleRate),
        );
        const slice = audio.samples.subarray(startSample, endSample);
        if (slice.length === 0) {
          throw new Error("Analysis window is empty.");
        }
        const raw = await analyzeAudio(slice, audio.sampleRate, {
          minBpm: mn,
          maxBpm: mx,
        });
        // Convert slice-relative offsets back to full-song beat phase.
        const out: AnalyzeResult = {
          ...raw,
          results: raw.results.map((r) => ({
            ...r,
            offset: wrapOffset(range.start + r.offset, r.bpm),
          })),
        };
        setResult(out);
        setSelectedIndex(0);
        setActiveSectionIndex(null);
        setStatus("done");
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setStatus("error");
      }
    },
    [minBpm, maxBpm],
  );

  const runSectionDetection = useCallback(
    async (audio: DecodedAudio, opts?: { minBpm: number; maxBpm: number }) => {
      const { minBpm: mn, maxBpm: mx } = opts ?? { minBpm, maxBpm };
      setError(null);
      setStatus("analyzing");
      try {
        const detected = await analyzeSections(audio.samples, audio.sampleRate, {
          minBpm: mn,
          maxBpm: mx,
        });
        setSections(detected);
        // Pick the longest steady section by default so a short intro doesn't
        // overshadow the main groove on multi-section songs.
        let bestIdx = 0;
        let bestDur = -1;
        detected.forEach((s, i) => {
          if (s.steady && s.results.length > 0 && s.end - s.start > bestDur) {
            bestDur = s.end - s.start;
            bestIdx = i;
          }
        });
        const firstIdx = bestIdx;
        const chosen = detected[firstIdx];
        if (chosen) {
          setActiveSectionIndex(firstIdx);
          setAnalysisRange({ start: chosen.start, end: chosen.end });
          setResult({ results: chosen.results, meterEstimate: chosen.meterEstimate });
          setSelectedIndex(0);
          setStatus("done");
        } else {
          const fallbackRange: AnalysisRange = {
            start: 0,
            end: Math.min(DEFAULT_ANALYSIS_SECONDS, audio.durationSeconds),
          };
          setAnalysisRange(fallbackRange);
          await analyzeRange(audio, fallbackRange, { minBpm: mn, maxBpm: mx });
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setStatus("error");
      }
    },
    [minBpm, maxBpm, analyzeRange],
  );

  const loadFile = useCallback(
    async (file: File) => {
      setCurrentFile(file);
      setError(null);
      setResult(null);
      setSections([]);
      setActiveSectionIndex(null);
      setDecoded(null);
      setSelectedIndex(0);
      try {
        setStatus("decoding");
        const decodedAudio = await decodeToMono(file);
        if (decodedAudio.samples.length === 0) {
          throw new Error("Decoded to zero samples.");
        }
        setDecoded(decodedAudio);
        setFileId((n) => n + 1);
        await runSectionDetection(decodedAudio);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setStatus("error");
      }
    },
    [runSectionDetection],
  );

  const busy = status === "decoding" || status === "analyzing";

  const handleReanalyze = useCallback(() => {
    const opts = commitOptions();
    if (decoded) {
      if (activeSectionIndex !== null || sections.length > 1) {
        void runSectionDetection(decoded, opts);
      } else {
        void analyzeRange(decoded, analysisRange, opts);
      }
    } else if (currentFile) {
      void loadFile(currentFile);
    }
  }, [
    decoded,
    activeSectionIndex,
    sections.length,
    analysisRange,
    currentFile,
    runSectionDetection,
    analyzeRange,
    loadFile,
    commitOptions,
  ]);

  const handleSelectSection = useCallback(
    (idx: number) => {
      const sec = sections[idx];
      if (!sec) return;
      setActiveSectionIndex(idx);
      setAnalysisRange({ start: sec.start, end: sec.end });
      setResult({ results: sec.results, meterEstimate: sec.meterEstimate });
      setSelectedIndex(0);
    },
    [sections],
  );

  const handleRangeCommit = useCallback(
    (next: AnalysisRange) => {
      setAnalysisRange(next);
      if (decoded) void analyzeRange(decoded, next);
    },
    [decoded, analyzeRange],
  );

  const handleDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setDragActive(false);
      const file = e.dataTransfer.files?.[0];
      if (file) void loadFile(file);
    },
    [loadFile],
  );

  return (
    <div className="flex w-full max-w-2xl flex-col gap-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        className={`flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
          dragActive ? "border-foreground bg-muted" : "border-border hover:border-foreground/40"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*,.mp3,.wav,.flac,.ogg,.m4a,.aac"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void loadFile(file);
            e.target.value = "";
          }}
        />
        {busy ? (
          <p className="text-sm text-muted-foreground">
            {status === "decoding" ? "Decoding..." : "Analyzing..."} {currentFile?.name}
          </p>
        ) : (
          <>
            <p className="text-sm font-medium text-foreground">
              Drop an audio file here, or click to choose one
            </p>
            <p className="text-xs text-muted-foreground">mp3, wav, flac, ogg, m4a, aac</p>
          </>
        )}
      </div>

      {currentFile && !busy && (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-xs text-muted-foreground">
          <span className="truncate">{currentFile.name}</span>
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={(e) => {
              e.stopPropagation();
              handleReanalyze();
            }}
          >
            Reanalyze
          </Button>
        </div>
      )}

      <details className="rounded-lg border border-border p-2.5 text-sm">
        <summary className="cursor-pointer font-medium text-foreground">Options</summary>
        <form
          className="mt-2 grid grid-cols-2 gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            handleReanalyze();
          }}
        >
          <div className="flex flex-col gap-1">
            <Label htmlFor={`${fieldId}-min-bpm`} className="text-xs text-muted-foreground">
              Min BPM
            </Label>
            <Input
              id={`${fieldId}-min-bpm`}
              type="number"
              inputMode="decimal"
              value={minBpmInput}
              onChange={(e) => setMinBpmInput(e.target.value)}
              onBlur={commitOptions}
            />
          </div>
          <div className="flex flex-col gap-1">
            <Label htmlFor={`${fieldId}-max-bpm`} className="text-xs text-muted-foreground">
              Max BPM
            </Label>
            <Input
              id={`${fieldId}-max-bpm`}
              type="number"
              inputMode="decimal"
              value={maxBpmInput}
              onChange={(e) => setMaxBpmInput(e.target.value)}
              onBlur={commitOptions}
            />
          </div>
          {/* Invisible submit target: without a submit control, Enter in a
              multi-field form doesn't reliably fire onSubmit in every browser. */}
          <button type="submit" className="hidden" aria-hidden="true" tabIndex={-1} />
        </form>
      </details>

      {error && (
        <p className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
          {error}
        </p>
      )}

      {result && (
        <div className="flex flex-col gap-2">
          {sections.length > 1 && (
            <div className="flex flex-wrap items-center gap-1.5">
              {sections.map((sec, idx) => {
                const active = activeSectionIndex === idx;
                const label = sec.steady && sec.results[0]
                  ? `${formatShortTime(sec.start)}–${formatShortTime(sec.end)} · ${sec.results[0].bpm.toFixed(2)}`
                  : `${formatShortTime(sec.start)}–${formatShortTime(sec.end)} · unsteady`;
                return (
                  <Button
                    key={idx}
                    type="button"
                    variant={active ? "default" : "outline"}
                    size="xs"
                    onClick={() => handleSelectSection(idx)}
                  >
                    {label}
                  </Button>
                );
              })}
            </div>
          )}

          {result.results.length > 0 ? (
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="border-b border-border text-left">
                  <th className="py-1 pr-4 font-medium">BPM</th>
                  <th className="py-1 pr-4 font-medium">Offset</th>
                  <th className="py-1 font-medium">Confidence</th>
                </tr>
              </thead>
              <tbody>
                {result.results.map((r, i) => (
                  <tr
                    key={i}
                    aria-selected={i === selectedIndex}
                    tabIndex={0}
                    onClick={() => setSelectedIndex(i)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedIndex(i);
                      }
                    }}
                    className={`cursor-pointer outline-none ${
                      i === selectedIndex
                        ? "bg-accent font-semibold text-foreground"
                        : "text-muted-foreground hover:bg-accent/50"
                    }`}
                  >
                    <td className="py-1 pr-4">
                      {r.bpm.toFixed(2)}
                      {i === 0 && <span className="ml-1.5 text-xs font-normal">(top)</span>}
                    </td>
                    <td className="py-1 pr-4">{formatOffset(r.offset)}</td>
                    <td className="py-1">
                      {formatCandidateLabel(r, i, result.results)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="rounded-lg border border-border px-3 py-2 text-xs text-muted-foreground">
              No steady beat detected in this section.
            </p>
          )}

          {result.meterEstimate && (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-xs">
              <span className="text-muted-foreground">Time signature</span>
              <span className="font-medium text-foreground">
                {result.meterEstimate.timeSignature}
                <span className="ml-1.5 font-normal text-muted-foreground">
                  ({Math.round(result.meterEstimate.confidence * 100)}%)
                </span>
              </span>
            </div>
          )}

          {decoded && (
            <WaveformView
              key={fileId}
              samples={decoded.samples}
              sampleRate={decoded.sampleRate}
              bpm={result.results[selectedIndex]?.bpm ?? 0}
              offset={result.results[selectedIndex]?.offset ?? 0}
              analysisRange={analysisRange}
              onAnalysisRangeCommit={handleRangeCommit}
            />
          )}
        </div>
      )}
    </div>
  );
}
