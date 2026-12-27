"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTheme } from "next-themes";
import { computePeaks, type Peaks } from "@/lib/waveform-peaks";
import { BeatPlayer } from "@/lib/beat-player";
import { persistOption, savedOr } from "@/lib/options-storage";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const OVERVIEW_HEIGHT = 60;
const DETAIL_HEIGHT = 184;
const DEFAULT_DETAIL_SPAN_S = 2;
const MIN_DETAIL_SPAN_S = 0.5;
const MAX_DETAIL_SPAN_S = 30;
const MIN_GRID_SPACING_PX = 3;
const MIN_ANALYSIS_SPAN_S = 5;
const HANDLE_HIT_PX = 9;
const MOVE_BAR_HEIGHT_PX = 14;

const GRID_COLOR = "#f59e0b";
const PLAYHEAD_COLOR = "#ef4444";

export interface AnalysisRange {
  start: number;
  end: number;
}

interface Props {
  samples: Float32Array;
  sampleRate: number;
  bpm: number;
  offset: number;
  analysisRange: AnalysisRange;
  onAnalysisRangeCommit: (range: AnalysisRange) => void;
}

type DragMode =
  | { kind: "seek" }
  | { kind: "left" }
  | { kind: "right" }
  | { kind: "move"; anchorTime: number; origStart: number; origEnd: number };

function clampBpm(bpm: number): number {
  if (!Number.isFinite(bpm) || bpm <= 0) return 1;
  return bpm;
}

interface Palette {
  wave: string;
  fg: string;
  bg: string;
  window: string;
}

function readPalette(el: HTMLElement): Palette {
  const cs = getComputedStyle(el);
  const v = (name: string, fallback: string) => cs.getPropertyValue(name).trim() || fallback;
  return {
    wave: v("--muted-foreground", "#888"),
    fg: v("--foreground", "#fff"),
    bg: v("--background", "#000"),
    window: v("--accent", "#eee"),
  };
}

function formatTime(seconds: number): string {
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const secs = s - mins * 60;
  return `${mins}:${secs.toFixed(2).padStart(5, "0")}`;
}

function formatShortTime(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function prepareCanvas(
  canvas: HTMLCanvasElement,
  cssHeight: number,
): { ctx: CanvasRenderingContext2D; width: number; height: number } | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const targetW = Math.max(1, Math.round(width * dpr));
  const targetH = Math.max(1, Math.round(cssHeight * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, cssHeight);
  return { ctx, width, height: cssHeight };
}

function drawPeaks(
  ctx: CanvasRenderingContext2D,
  peaks: Peaks,
  width: number,
  height: number,
  color: string,
) {
  const mid = height / 2;
  const scale = height / 2;
  ctx.fillStyle = color;
  const n = Math.min(peaks.min.length, width);
  for (let x = 0; x < n; x++) {
    const top = mid - peaks.max[x] * scale;
    const bottom = mid - peaks.min[x] * scale;
    ctx.fillRect(x, top, 1, Math.max(1, bottom - top));
  }
}

function drawGrid(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  bpm: number,
  offset: number,
  fromTime: number,
  toTime: number,
) {
  if (bpm <= 0) return;
  const interval = 60 / bpm;
  const span = toTime - fromTime;
  if (span <= 0) return;
  const pxPerBeat = (interval / span) * width;
  if (pxPerBeat < MIN_GRID_SPACING_PX) return;

  ctx.strokeStyle = GRID_COLOR;
  ctx.lineWidth = 1;
  ctx.beginPath();
  const first = Math.max(0, Math.ceil((fromTime - offset) / interval));
  for (let n = first; ; n++) {
    const t = offset + n * interval;
    if (t > toTime) break;
    const x = Math.round(((t - fromTime) / span) * width) + 0.5;
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  ctx.stroke();
}

export default function WaveformView({
  samples,
  sampleRate,
  bpm,
  offset,
  analysisRange,
  onAnalysisRangeCommit,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const overviewRef = useRef<HTMLCanvasElement>(null);
  const detailRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<number | null>(null);
  const dragRef = useRef<DragMode | null>(null);

  const duration = samples.length / sampleRate;
  const maxSpan = Math.min(MAX_DETAIL_SPAN_S, Math.max(MIN_DETAIL_SPAN_S, duration));

  const [width, setWidth] = useState(0);
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [musicVolume, setMusicVolume] = useState(() => savedOr("musicVolume", 1));
  const [clickVolume, setClickVolume] = useState(() => savedOr("clickVolume", 1));
  const [detailSpan, setDetailSpan] = useState(() =>
    Math.min(DEFAULT_DETAIL_SPAN_S, maxSpan),
  );
  const [draftRange, setDraftRange] = useState<AnalysisRange>(analysisRange);
  const [hoverCursor, setHoverCursor] = useState<string>("cursor-pointer");
  const { resolvedTheme } = useTheme();

  const [customBpm, setCustomBpm] = useState(bpm);
  const [customOffset, setCustomOffset] = useState(offset);
  const [bpmInput, setBpmInput] = useState(() => bpm.toFixed(2));
  const [offsetInput, setOffsetInput] = useState(() => (offset * 1000).toFixed(1));

  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect -- syncing on candidate/re-analysis change */
    setCustomBpm(bpm);
    setCustomOffset(offset);
    setBpmInput(bpm.toFixed(2));
    setOffsetInput((offset * 1000).toFixed(1));
    /* eslint-enable react-hooks/set-state-in-effect */
  }, [bpm, offset]);

  const [player] = useState(() => new BeatPlayer());

  useEffect(() => {
    /* eslint-disable-next-line react-hooks/set-state-in-effect */
    setDraftRange(analysisRange);
    if (player.currentTime < analysisRange.start || player.currentTime >= analysisRange.end) {
      player.seek(analysisRange.start);
      setPlayhead(player.currentTime);
    }
  }, [analysisRange, player]);

  useEffect(() => {
    player.load(samples, sampleRate);
    return () => player.dispose();
  }, [player, samples, sampleRate]);

  useEffect(() => {
    player.setGrid(customBpm, customOffset);
  }, [player, customBpm, customOffset]);

  const applyBpm = useCallback((next: number) => {
    const clamped = clampBpm(next);
    setCustomBpm(clamped);
    setBpmInput(clamped.toFixed(2));
  }, []);

  const applyOffsetMs = useCallback((ms: number) => {
    const safeMs = Number.isFinite(ms) ? ms : 0;
    setCustomOffset(safeMs / 1000);
    setOffsetInput(safeMs.toFixed(1));
  }, []);

  const handleBpmInput = useCallback((raw: string) => {
    setBpmInput(raw);
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed) && parsed > 0) setCustomBpm(parsed);
  }, []);

  const handleOffsetInput = useCallback((raw: string) => {
    setOffsetInput(raw);
    const parsed = parseFloat(raw);
    if (Number.isFinite(parsed)) setCustomOffset(parsed / 1000);
  }, []);

  const resetToDetected = useCallback(() => {
    setCustomBpm(bpm);
    setCustomOffset(offset);
    setBpmInput(bpm.toFixed(2));
    setOffsetInput((offset * 1000).toFixed(1));
  }, [bpm, offset]);

  const zoomBy = useCallback(
    (factor: number) => {
      setDetailSpan((prev) =>
        Math.max(MIN_DETAIL_SPAN_S, Math.min(maxSpan, prev * factor)),
      );
    },
    [maxSpan],
  );

  // Non-passive wheel listener on the detail canvas so scrolling zooms without
  // scrolling the page.
  useEffect(() => {
    const canvas = detailRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomBy(e.deltaY > 0 ? 1.25 : 0.8);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [zoomBy]);

  useEffect(() => {
    player.setClickEnabled(true);
  }, [player]);

  useEffect(() => {
    player.setMusicVolume(musicVolume);
  }, [player, musicVolume]);

  useEffect(() => {
    player.setClickVolume(clickVolume);
  }, [player, clickVolume]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const overviewPeaks = useMemo(
    () => (width > 0 ? computePeaks(samples, width) : null),
    [samples, width],
  );

  const detailFrom = Math.max(
    0,
    Math.min(playhead - detailSpan / 2, Math.max(0, duration - detailSpan)),
  );

  const draw = useCallback(() => {
    const container = containerRef.current;
    const overview = overviewRef.current;
    const detail = detailRef.current;
    if (!container || !overview || !detail || !overviewPeaks) return;
    const palette = readPalette(container);
    const head = player.currentTime;
    const span = Math.min(detailSpan, Math.max(MIN_DETAIL_SPAN_S, duration));
    const from = Math.max(0, Math.min(head - span / 2, Math.max(0, duration - span)));
    const to = from + span;

    const ov = prepareCanvas(overview, OVERVIEW_HEIGHT);
    if (ov) {
      // 1. Waveform + beat grid first.
      drawPeaks(ov.ctx, overviewPeaks, ov.width, ov.height, palette.wave);
      drawGrid(ov.ctx, ov.width, ov.height, customBpm, customOffset, 0, duration);

      if (duration > 0) {
        const rx1 = Math.round((draftRange.start / duration) * ov.width);
        const rx2 = Math.round((draftRange.end / duration) * ov.width);
        const rw = Math.max(6, rx2 - rx1);

        // 2. Dim regions OUTSIDE the analysis window so the active range pops
        // cleanly even on brickwalled waveforms.
        ov.ctx.save();
        ov.ctx.fillStyle = palette.bg;
        ov.ctx.globalAlpha = 0.65;
        if (rx1 > 0) ov.ctx.fillRect(0, 0, rx1, ov.height);
        if (rx1 + rw < ov.width) {
          ov.ctx.fillRect(rx1 + rw, 0, ov.width - (rx1 + rw), ov.height);
        }
        ov.ctx.restore();

        // 3. Crisp frame + left/right pill handles ON TOP of the waveform.
        ov.ctx.strokeStyle = palette.fg;
        ov.ctx.lineWidth = 1.5;
        ov.ctx.strokeRect(rx1 + 0.75, 0.75, Math.max(2, rw - 1.5), ov.height - 1.5);

        const pillW = 6;
        const pillH = 18;
        const pillY = (ov.height - pillH) / 2;
        ov.ctx.fillStyle = palette.fg;
        for (const edgeX of [rx1, rx1 + rw]) {
          const px = Math.max(0, Math.min(ov.width - pillW, edgeX - pillW / 2));
          ov.ctx.beginPath();
          ov.ctx.roundRect(px, pillY, pillW, pillH, 3);
          ov.ctx.fill();
        }

        // 4. Detail viewport bracket at the bottom edge + red playhead.
        const wx = (from / duration) * ov.width;
        const ww = Math.max(3, (span / duration) * ov.width);
        ov.ctx.fillStyle = GRID_COLOR;
        ov.ctx.fillRect(wx, ov.height - 3, ww, 3);

        ov.ctx.strokeStyle = PLAYHEAD_COLOR;
        ov.ctx.lineWidth = 1.5;
        ov.ctx.beginPath();
        const hx = Math.round((head / duration) * ov.width) + 0.5;
        ov.ctx.moveTo(hx, 0);
        ov.ctx.lineTo(hx, ov.height);
        ov.ctx.stroke();
      }
    }

    const dt = prepareCanvas(detail, DETAIL_HEIGHT);
    if (dt) {
      const peaks = computePeaks(
        samples,
        dt.width,
        Math.floor(from * sampleRate),
        Math.ceil(to * sampleRate),
      );
      drawPeaks(dt.ctx, peaks, dt.width, dt.height, palette.wave);
      drawGrid(dt.ctx, dt.width, dt.height, customBpm, customOffset, from, to);
      dt.ctx.strokeStyle = PLAYHEAD_COLOR;
      dt.ctx.lineWidth = 1;
      dt.ctx.beginPath();
      const hx = Math.round(((head - from) / span) * dt.width) + 0.5;
      dt.ctx.moveTo(hx, 0);
      dt.ctx.lineTo(hx, dt.height);
      dt.ctx.stroke();
    }
  }, [
    overviewPeaks,
    samples,
    sampleRate,
    duration,
    detailSpan,
    draftRange,
    customBpm,
    customOffset,
    player,
  ]);

  useEffect(() => {
    draw();
  }, [draw, playhead, resolvedTheme]);

  useEffect(() => {
    if (!playing) return;
    const tick = () => {
      if (!player.isPlaying) {
        setPlaying(false);
        setPlayhead(player.currentTime);
        return;
      }
      setPlayhead(player.currentTime);
      draw();
      frameRef.current = requestAnimationFrame(tick);
    };
    frameRef.current = requestAnimationFrame(tick);
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    };
  }, [playing, player, draw]);

  const togglePlay = useCallback(() => {
    if (player.isPlaying) {
      player.pause();
      setPlaying(false);
      setPlayhead(player.currentTime);
    } else {
      if (player.currentTime < draftRange.start || player.currentTime >= draftRange.end) {
        player.seek(draftRange.start);
        setPlayhead(player.currentTime);
      }
      void player.play().then(() => setPlaying(player.isPlaying));
    }
  }, [player, draftRange]);

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.code !== "Space" && e.key !== " ") return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [togglePlay]);

  const seekFromEvent = useCallback(
    (clientX: number, el: HTMLElement, fromTime: number, span: number) => {
      const rect = el.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const t = fromTime + frac * span;
      player.seek(t);
      setPlayhead(player.currentTime);
    },
    [player],
  );

  const hitTestOverview = useCallback(
    (clientX: number, clientY: number, el: HTMLElement): "left" | "right" | "move" | "seek" => {
      if (duration <= 0) return "seek";
      const rect = el.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      const rx1 = (draftRange.start / duration) * rect.width;
      const rx2 = (draftRange.end / duration) * rect.width;
      if (Math.abs(x - rx1) <= HANDLE_HIT_PX) return "left";
      if (Math.abs(x - rx2) <= HANDLE_HIT_PX) return "right";
      if (x > rx1 && x < rx2 && y <= MOVE_BAR_HEIGHT_PX) return "move";
      return "seek";
    },
    [duration, draftRange],
  );

  const minRangeSpan = Math.min(MIN_ANALYSIS_SPAN_S, duration);

  return (
    <div ref={containerRef} className="flex flex-col gap-2">
      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span>
          Analysis window:{" "}
          <span className="font-mono text-foreground">
            {formatShortTime(draftRange.start)}–{formatShortTime(draftRange.end)}
          </span>
        </span>
        {(draftRange.start > 0.5 || draftRange.end < duration - 0.5) && (
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={() => onAnalysisRangeCommit({ start: 0, end: duration })}
          >
            Full song
          </Button>
        )}
      </div>

      <canvas
        ref={overviewRef}
        style={{ height: OVERVIEW_HEIGHT }}
        className={`w-full rounded-lg border border-border ${hoverCursor}`}
        onPointerDown={(e) => {
          const el = e.currentTarget;
          el.setPointerCapture(e.pointerId);
          const hit = hitTestOverview(e.clientX, e.clientY, el);
          if (hit === "left") {
            dragRef.current = { kind: "left" };
          } else if (hit === "right") {
            dragRef.current = { kind: "right" };
          } else if (hit === "move") {
            const rect = el.getBoundingClientRect();
            const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            dragRef.current = {
              kind: "move",
              anchorTime: frac * duration,
              origStart: draftRange.start,
              origEnd: draftRange.end,
            };
          } else {
            dragRef.current = { kind: "seek" };
            seekFromEvent(e.clientX, el, 0, duration);
          }
        }}
        onPointerMove={(e) => {
          const el = e.currentTarget;
          const drag = dragRef.current;
          if (!drag) {
            const hit = hitTestOverview(e.clientX, e.clientY, el);
            setHoverCursor(
              hit === "left" || hit === "right"
                ? "cursor-ew-resize"
                : hit === "move"
                  ? "cursor-grab"
                  : "cursor-pointer",
            );
            return;
          }
          if (drag.kind === "seek") {
            seekFromEvent(e.clientX, el, 0, duration);
            return;
          }
          const rect = el.getBoundingClientRect();
          const t = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) * duration;
          if (drag.kind === "left") {
            setDraftRange((prev) => ({
              start: Math.min(t, prev.end - minRangeSpan),
              end: prev.end,
            }));
          } else if (drag.kind === "right") {
            setDraftRange((prev) => ({
              start: prev.start,
              end: Math.max(t, prev.start + minRangeSpan),
            }));
          } else if (drag.kind === "move") {
            const widthS = drag.origEnd - drag.origStart;
            const delta = t - drag.anchorTime;
            const nextStart = Math.max(0, Math.min(duration - widthS, drag.origStart + delta));
            setDraftRange({ start: nextStart, end: nextStart + widthS });
          }
        }}
        onPointerUp={() => {
          const drag = dragRef.current;
          dragRef.current = null;
          if (
            drag &&
            drag.kind !== "seek" &&
            (Math.abs(draftRange.start - analysisRange.start) > 0.05 ||
              Math.abs(draftRange.end - analysisRange.end) > 0.05)
          ) {
            onAnalysisRangeCommit(draftRange);
          }
        }}
      />
      <canvas
        ref={detailRef}
        style={{ height: DETAIL_HEIGHT }}
        className="w-full cursor-pointer rounded-lg border border-border"
        onPointerDown={(e) =>
          seekFromEvent(e.clientX, e.currentTarget, detailFrom, detailSpan)
        }
      />

      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-3">
          <Button type="button" variant="outline" size="xs" onClick={togglePlay}>
            {playing ? "Pause" : "Play"}
          </Button>
          <span className="font-mono tabular-nums">
            {formatTime(playhead)} / {formatTime(duration)}
          </span>
          <div className="flex items-center gap-1.5">
            <Label htmlFor="waveform-music-volume" className="text-xs font-normal">
              Music
            </Label>
            <input
              id="waveform-music-volume"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={musicVolume}
              onChange={(e) => {
                const v = Number(e.target.value);
                setMusicVolume(v);
                persistOption("musicVolume", v);
              }}
              className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-border accent-foreground"
            />
          </div>
          <div className="flex items-center gap-1.5">
            <Label htmlFor="waveform-click-volume" className="text-xs font-normal">
              Metronome
            </Label>
            <input
              id="waveform-click-volume"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={clickVolume}
              onChange={(e) => {
                const v = Number(e.target.value);
                setClickVolume(v);
                persistOption("clickVolume", v);
              }}
              className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-border accent-foreground"
            />
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <span>Zoom</span>
          <Button type="button" variant="outline" size="xs" onClick={() => zoomBy(1.25)}>
            -
          </Button>
          <span className="w-10 text-center font-mono tabular-nums">
            {detailSpan.toFixed(1)}s
          </span>
          <Button type="button" variant="outline" size="xs" onClick={() => zoomBy(0.8)}>
            +
          </Button>
        </div>
      </div>

      <div className="flex flex-col gap-2 rounded-lg border border-border p-2 text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <Label htmlFor="waveform-bpm" className="text-xs font-normal">
              BPM
            </Label>
            <Input
              id="waveform-bpm"
              type="number"
              inputMode="decimal"
              step={0.01}
              min={1}
              value={bpmInput}
              onChange={(e) => handleBpmInput(e.target.value)}
              className="h-6 w-20 px-1.5 py-0 text-xs"
            />
          </div>
          <div className="flex items-center gap-1.5">
            <Label htmlFor="waveform-offset" className="text-xs font-normal">
              Offset (ms)
            </Label>
            <Input
              id="waveform-offset"
              type="number"
              inputMode="decimal"
              step={1}
              value={offsetInput}
              onChange={(e) => handleOffsetInput(e.target.value)}
              className="h-6 w-20 px-1.5 py-0 text-xs"
            />
          </div>
          {(customBpm !== bpm || customOffset !== offset) && (
            <Button type="button" variant="outline" size="xs" onClick={resetToDetected}>
              Reset
            </Button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-normal">BPM</span>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyBpm(customBpm * 0.5)}
            >
              0.5x
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyBpm(customBpm * 2)}
            >
              2x
            </Button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-normal">Offset</span>
            <Button
              type="button"
              variant="outline"
              size="xs"
              disabled={customBpm <= 0}
              onClick={() => {
                if (customBpm > 0) applyOffsetMs(customOffset * 1000 - 30000 / customBpm);
              }}
            >
              -1/2 beat
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyOffsetMs(customOffset * 1000 - 10)}
            >
              -10ms
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyOffsetMs(customOffset * 1000 - 1)}
            >
              -1ms
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyOffsetMs(customOffset * 1000 + 1)}
            >
              +1ms
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => applyOffsetMs(customOffset * 1000 + 10)}
            >
              +10ms
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              disabled={customBpm <= 0}
              onClick={() => {
                if (customBpm > 0) applyOffsetMs(customOffset * 1000 + 30000 / customBpm);
              }}
            >
              +1/2 beat
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
