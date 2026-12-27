#!/usr/bin/env python3
"""Evaluate tempo-cli --sections on a folder of osu! beatmap pack .zip files."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path


def parse_osu(text: str):
    audio, tps, hits, sec = None, [], [], ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s
            continue
        if sec == "[General]" and s.startswith("AudioFilename:"):
            audio = s.split(":", 1)[1].strip()
        elif sec == "[TimingPoints]" and "," in s:
            p = s.split(",")
            if len(p) >= 7 and p[6] == "1":
                bl = float(p[1])
                if bl > 0 and 35 <= 60000.0 / bl <= 320:
                    tps.append((float(p[0]), bl, 60000.0 / bl, int(p[2])))
        elif sec == "[HitObjects]" and "," in s:
            p = s.split(",")
            if len(p) >= 3:
                try:
                    hits.append(float(p[2]))
                except ValueError:
                    pass
    return audio, tps, hits


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark tempo-cli --sections against osu! pack .zip files")
    ap.add_argument("--packs-dir", default="osu-maps", help="Directory containing beatmap pack .zip files")
    ap.add_argument("--cli", default="target/release/tempo-cli.exe" if os.name == "nt" else "target/release/tempo-cli")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()

    zips = sorted(str(p) for p in Path(args.packs_dir).glob("*.zip"))
    tasks = []
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".osz"):
                    tasks.append((zp, name))
    print(f"Found {len(tasks)} .osz beatmaps across {len(zips)} packs")
    tmp_dir = tempfile.mkdtemp(prefix="osu_bench_")

    def eval_one(idx_task):
        idx, (zp, osz_name) = idx_task
        try:
            with zipfile.ZipFile(zp) as outer:
                osz_bytes = outer.read(osz_name)
            with zipfile.ZipFile(io.BytesIO(osz_bytes)) as inner:
                osus = [n for n in inner.namelist() if n.lower().endswith(".osu")]
                if not osus:
                    return None
                osu_name = max(osus, key=lambda n: inner.getinfo(n).file_size)
                audio, tps, hits = parse_osu(inner.read(osu_name).decode("utf-8", errors="ignore"))
                if not audio or not tps:
                    return None
                alow = audio.lower()
                match = next((n for n in inner.namelist() if n.lower() == alow or os.path.basename(n).lower() == alow), None)
                if not match or not match.lower().endswith((".mp3", ".ogg", ".wav")):
                    return None
                out_audio = os.path.join(tmp_dir, f"m_{idx}{os.path.splitext(match)[1].lower()}")
                Path(out_audio).write_bytes(inner.read(match))
        except Exception:
            return None

        try:
            r = subprocess.run([args.cli, "--sections", "--duration", "300", "--json", out_audio], capture_output=True, text=True)
            if r.returncode != 0 or not r.stdout.strip():
                return None
            out = json.loads(r.stdout)
            secs = out.get("sections", [])
            if not secs:
                return None
            main_sec = max(secs, key=lambda s: s["end"] - s["start"])
            cands = main_sec.get("candidates", [])
            if not cands:
                return None
            top = cands[0]
            gt_bpm = tps[0][2]
            is_const = len({round(b, 1) for _, _, b, _ in tps}) == 1
            pred_bpm = top["bpm"]
            exact = abs(pred_bpm - gt_bpm) <= 0.5
            oct_ok = exact or abs(pred_bpm - 2 * gt_bpm) <= 1.0 or abs(pred_bpm - 0.5 * gt_bpm) <= 0.5
            err_ms = None
            if exact:
                bl_ms = 60000.0 / gt_bpm
                diff = (top["offset"] * 1000.0 - tps[0][0]) % bl_ms
                if diff > bl_ms / 2:
                    diff -= bl_ms
                err_ms = diff
            meter = main_sec.get("meter") or {}
            return {
                "is_const": is_const,
                "n_secs": len(secs),
                "exact": exact,
                "oct": oct_ok,
                "err_ms": err_ms,
                "gt_m": tps[0][3],
                "pred_m": meter.get("label", "unknown"),
            }
        finally:
            try:
                os.remove(out_audio)
            except OSError:
                pass

    t0 = time.perf_counter()
    res = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(eval_one, enumerate(tasks)):
            if r is not None:
                res.append(r)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    dt = time.perf_counter() - t0
    const = [r for r in res if r["is_const"]]
    errs = [r["err_ms"] for r in const if r["err_ms"] is not None]
    print(f"Benchmarked {len(res)} maps in {dt:.1f}s ({dt / max(1, len(res)) * 1000:.0f} ms/song)")
    print(f"  Constant ({len(const)}): 1-sec={sum(r['n_secs']==1 for r in const)}/{len(const)}, "
          f"octave={sum(r['oct'] for r in const)}/{len(const)}, exact={sum(r['exact'] for r in const)}/{len(const)}")
    if errs:
        w40 = sum(abs(e) <= 40.0 for e in errs)
        print(f"  Offset: median={statistics.median(errs):+.1f}ms, within +-40ms={w40}/{len(errs)} ({w40/len(errs)*100:.1f}%)")


if __name__ == "__main__":
    main()
