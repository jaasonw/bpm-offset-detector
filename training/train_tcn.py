#!/usr/bin/env python3
"""Offline dataset builder, trainer, and int8 Rust exporter for the dw_96_9b beat TCN.

Requirements: Python 3.10+, numpy, torch (CUDA recommended), and ffmpeg on PATH.
Keep dataset caches (.npz) and checkpoints (.pt) outside git.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import glob
import os
import random
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 22050
N_FFT = 1024
HOP = 441  # 50 Hz (20 ms/frame)
N_MELS = 40
CLIP_FRAMES = 2000  # 40 s


def _make_mel_fb() -> np.ndarray:
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    hz = mel_to_hz(np.linspace(hz_to_mel(30.0), hz_to_mel(10000.0), N_MELS + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    fb = np.zeros((N_MELS, len(freqs)), dtype=np.float32)
    for i in range(N_MELS):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(
            0.0,
            np.minimum((freqs - lo) / max(1e-6, mid - lo), (hi - freqs) / max(1e-6, hi - mid)),
        )
    return fb


MEL_FB = _make_mel_fb()
HANN = np.hanning(N_FFT).astype(np.float32)


def compute_logmel(pcm: np.ndarray) -> np.ndarray | None:
    if len(pcm) < N_FFT:
        return None
    n_frames = 1 + (len(pcm) - N_FFT) // HOP
    if n_frames < 500:
        return None
    idx = np.arange(N_FFT)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    spec = np.abs(np.fft.rfft(pcm[idx] * HANN[None, :], axis=1)).astype(np.float32)
    logmel = np.log1p(10.0 * (spec @ MEL_FB.T))
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-5)
    return logmel.astype(np.float16)


class DepthwiseTCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 5, drop: float = 0.12) -> None:
        super().__init__()
        pad = (k // 2) * dilation
        self.dw = nn.Conv1d(ch, ch, kernel_size=k, padding=pad, dilation=dilation, groups=ch)
        self.bn1 = nn.BatchNorm1d(ch)
        self.pw1 = nn.Conv1d(ch, ch, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(drop)
        self.pw2 = nn.Conv1d(ch, ch, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.bn1(self.dw(x)))
        h = F.elu(self.bn2(self.pw1(h)))
        h = self.drop(h)
        h = F.elu(self.bn3(self.pw2(h)))
        return x + h


class BeatTCN(nn.Module):
    def __init__(self, ch: int = 96, n_blocks: int = 9, k: int = 5, drop: float = 0.12) -> None:
        super().__init__()
        self.fe = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.MaxPool2d((1, 4)),
            nn.Conv2d(16, 24, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(24),
            nn.ELU(),
            nn.MaxPool2d((1, 5)),
            nn.Conv2d(24, ch, kernel_size=(1, 2)),
            nn.BatchNorm2d(ch),
            nn.ELU(),
        )
        self.tcn = nn.Sequential(*[DepthwiseTCNBlock(ch, 2**i, k=k, drop=drop) for i in range(n_blocks)])
        self.head = nn.Conv1d(ch, 2, kernel_size=1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.fe(mel.unsqueeze(1)).squeeze(-1)
        return self.head(self.tcn(h))


def beat_f1(probs: np.ndarray, targets: np.ndarray, tol: int = 2, thresh: float = 0.5) -> float:
    tp = fp = fn = 0
    for p, t in zip(probs, targets):
        gt = [i for i in range(1, len(t) - 1) if t[i] >= 0.99 and t[i] >= t[i - 1] and t[i] >= t[i + 1]]
        pr = []
        last = -10
        for i in range(1, len(p) - 1):
            if p[i] >= thresh and p[i] >= p[i - 1] and p[i] >= p[i + 1] and i - last >= 5:
                pr.append(i)
                last = i
        used = set()
        for q in pr:
            hit = next((g for g in gt if g not in used and abs(g - q) <= tol), None)
            if hit is not None:
                used.add(hit)
                tp += 1
            else:
                fp += 1
        fn += len(gt) - len(used)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return 2.0 * prec * rec / max(1e-9, prec + rec)


def _widen(arr: np.ndarray, fr: int, vlen: int) -> None:
    if 0 <= fr < vlen:
        arr[fr] = 1.0
        if fr > 0:
            arr[fr - 1] = max(float(arr[fr - 1]), 0.5)
        if fr + 1 < vlen:
            arr[fr + 1] = max(float(arr[fr + 1]), 0.5)


def cmd_build_beats(args: argparse.Namespace) -> None:
    """Build .npz cache from a folder of WAVs paired with .beats annotation files."""
    wavs = {Path(p).stem: p for p in glob.glob(os.path.join(args.audio_dir, "**", "*.wav"), recursive=True)}
    jobs = []
    for bf in sorted(glob.glob(os.path.join(args.beats_dir, "**", "*.beats"), recursive=True)):
        stem = Path(bf).stem
        key = stem
        if stem not in wavs and stem.startswith("gtzan_"):
            parts = stem[len("gtzan_") :].rsplit("_", 1)
            if len(parts) == 2:
                key = f"{parts[0]}.{parts[1]}"
        if key in wavs:
            jobs.append((wavs[key], bf))
    print(f"Matched {len(jobs)} WAV + .beats pairs")

    def work(item: tuple[str, str]):
        wav_path, beats_path = item
        beats, downs = [], []
        for line in open(beats_path, encoding="utf-8", errors="ignore"):
            parts = line.strip().split()
            if not parts:
                continue
            try:
                t = float(parts[0])
            except ValueError:
                continue
            beats.append(t)
            if len(parts) >= 2:
                try:
                    if int(round(float(parts[1]))) == 1:
                        downs.append(t)
                except ValueError:
                    pass
        if len(beats) < 10:
            return None
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", wav_path, "-ac", "1", "-ar", str(SR), "-t", "42", "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
        if p.returncode != 0 or len(p.stdout) < SR * 10 * 4:
            return None
        mel = compute_logmel(np.frombuffer(p.stdout, dtype=np.float32))
        if mel is None:
            return None
        vlen = min(mel.shape[0], CLIP_FRAMES)
        X_pad = np.zeros((CLIP_FRAMES, N_MELS), dtype=np.float16)
        X_pad[:vlen] = mel[:vlen]
        yb = np.zeros(CLIP_FRAMES, dtype=np.float16)
        yd = np.zeros(CLIP_FRAMES, dtype=np.float16)
        fps = SR / HOP
        for t in beats:
            _widen(yb, int(round(t * fps)), vlen)
        for t in downs:
            _widen(yd, int(round(t * fps)), vlen)
        return (X_pad, yb, yd, vlen)

    Xs, ybs, yds, vlens = [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
        for res in ex.map(work, jobs):
            if res is not None:
                Xs.append(res[0])
                ybs.append(res[1])
                yds.append(res[2])
                vlens.append(res[3])
    np.savez(args.out, X=np.stack(Xs), yb=np.stack(ybs), yd=np.stack(yds), vlen=np.array(vlens, dtype=np.int32))
    print(f"Saved {len(Xs)} clips to {args.out}")


def cmd_export(args: argparse.Namespace) -> None:
    """Fold BatchNorm into Conv layers, quantize per-channel to int8, and write tcn_weights.bin."""
    model = BeatTCN(ch=96, n_blocks=9, k=5)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    def fold(conv: nn.Module, bn: nn.Module | None) -> tuple[torch.Tensor, torch.Tensor]:
        w = conv.weight.detach().float().clone()
        b = conv.bias.detach().float().clone() if conv.bias is not None else torch.zeros(w.size(0))
        if bn is None:
            return w, b
        inv = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
        shape = [w.size(0)] + [1] * (w.ndim - 1)
        return w * inv.view(*shape), (b - bn.running_mean.detach().float()) * inv + bn.bias.detach().float()

    def pack(buf: bytearray, w: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wf = w.view(w.size(0), -1)
        scales = wf.abs().amax(dim=1).clamp(min=1e-7) / 127.0
        q = torch.round(wf / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        buf.extend(scales.numpy().astype("<f4").tobytes())
        buf.extend(b.numpy().astype("<f4").tobytes())
        buf.extend(q.numpy().tobytes())
        return (q.float() * scales.unsqueeze(1)).view_as(w), b

    buf = bytearray(b"TCN1" + struct.pack("<II", 96, 9))
    fe = model.fe
    for conv, bn in [(fe[0], fe[1]), (fe[4], fe[5]), (fe[8], fe[9])]:
        qw, qb = pack(buf, *fold(conv, bn))
        conv.weight.data.copy_(qw)
        conv.bias.data.copy_(qb)
        bn.weight.data.fill_(1.0); bn.bias.data.zero_()
        bn.running_mean.zero_(); bn.running_var.fill_(1.0); bn.eps = 1e-12
    for blk in model.tcn:
        for conv, bn in [(blk.dw, blk.bn1), (blk.pw1, blk.bn2), (blk.pw2, blk.bn3)]:
            qw, qb = pack(buf, *fold(conv, bn))
            conv.weight.data.copy_(qw)
            conv.bias.data.copy_(qb)
            bn.weight.data.fill_(1.0); bn.bias.data.zero_()
            bn.running_mean.zero_(); bn.running_var.fill_(1.0); bn.eps = 1e-12
    qw, qb = pack(buf, *fold(model.head, None))
    model.head.weight.data.copy_(qw)
    model.head.bias.data.copy_(qb)

    Path(args.out).write_bytes(buf)
    print(f"Wrote {args.out} ({len(buf):,} bytes = {len(buf) / 1024:.1f} KB)")

    # Print parity vector for crates/tempo-core/src/tcn.rs::tests::rust_tcn_matches_pytorch_parity_vector
    t = np.arange(SR * 12, dtype=np.float32) / SR
    pcm = np.zeros_like(t)
    for k in range(24):
        pos = int(k * 0.5 * SR)
        amp = 0.9 if k % 4 == 0 else 0.5
        seg = np.arange(800, dtype=np.float32)
        env = amp * np.exp(-seg / 180.0) * np.sin(2.0 * np.pi * (120.0 if k % 4 == 0 else 300.0) * seg / SR)
        end = min(len(pcm), pos + 800)
        pcm[pos:end] += env[: end - pos]
    mel = compute_logmel(pcm).astype(np.float32)
    with torch.no_grad():
        pr = torch.sigmoid(model(torch.from_numpy(mel).unsqueeze(0)))[0].numpy()
    print("Parity pb[100:110]:", [round(float(v), 5) for v in pr[0, 100:110]])
    print("Parity pd[100:110]:", [round(float(v), 5) for v in pr[1, 100:110]])


def main() -> None:
    ap = argparse.ArgumentParser(description="dw_96_9b beat-tracker TCN dataset & export helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-beats", help="Build .npz from WAV folder + .beats annotation folder")
    p_b.add_argument("--audio-dir", required=True)
    p_b.add_argument("--beats-dir", required=True)
    p_b.add_argument("--out", required=True)
    p_b.set_defaults(func=cmd_build_beats)

    p_e = sub.add_parser("export", help="Fold BN, quantize int8, and write tcn_weights.bin")
    p_e.add_argument("--ckpt", required=True)
    p_e.add_argument("--out", default="crates/tempo-core/src/tcn_weights.bin")
    p_e.set_defaults(func=cmd_export)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
