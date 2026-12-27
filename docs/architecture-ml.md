# ML Architecture & Evaluation

This document describes the neural beat tracker, the beat-synchronous meter classifier, the offline training setup, quantization, and holdout benchmarks for ML and MIR practitioners.

## System overview

```mermaid
flowchart LR
    PCM["Mono PCM (f32)"] --> MEL["50 Hz 40-band HTK log-mel"]
    MEL --> TCN["dw_96_9b 1D-TCN (int8, 196 KB)"]
    TCN --> DEC["Periodicity + Phase Coherence Decoder"]
    DEC --> SNAP["Local Transient Snap [-15ms, +45ms]"]
    SNAP --> GRID["BPM, Offset & Sections"]
    PCM --> ONS["Complex-Domain Onsets"]
    GRID --> FEAT["96-dim Beat-Synchronous Features"]
    ONS --> FEAT
    FEAT --> MLP["96 -> 64 -> 32 -> 3 MLP (33 KB)"]
    MLP --> METER["Time Signature (4/4, 3/4, 6/8, 12/8, unknown)"]
```

All inference runs in pure Rust (`crates/tempo-core`) with `rustfft` as the only crate dependency. The compiled WebAssembly binary (`web/public/wasm/tempo_wasm_bg.wasm`) is ~761 KB total and executes inside a browser Web Worker with no ONNX, WebGPU, or JS ML runtime. Offline training and export scripts live in [`training/`](../training/).

Audio shorter than 10s, low-coherence tracks (`coherence < 0.40`), and direct `calculate_bpm` calls fall back to the DSP complex-domain onset and gap-confidence pipeline (`onset.rs`, `interval.rs`, `gapdata.rs`, `bpm.rs`).

## 1. Neural beat tracker (`tcn.rs`, `tcn_weights.bin`)

### Input representation

- Mono PCM is resampled to `22,050 Hz` (2:1 box decimation from 44.1 kHz, linear interpolation otherwise).
- STFT: `n_fft = 1024`, symmetric Hann window (`N - 1` denominator matching `np.hanning`), `hop = 441` (exact `50 Hz`, `20 ms/frame`).
- Filterbank: 40 HTK triangular mel bands spanning `30 Hz` to `10,000 Hz`.
- Compression and normalization: `log1p(10 * mag)`, followed by per-clip zero-mean unit-variance standardization so loudness differences do not shift activations.

### Model architecture (`dw_96_9b`)

The model follows a compact Böck-style dilated TCN with depthwise-separable convolutions to maximize receptive field and channel width under a tight browser weight budget (`186,794` parameters total):

| Stage | Layers | Output shape | Notes |
|---|---|---|---|
| Front-end 1 | `Conv2d(1 -> 16, 3x3, pad=1)` + BN + ELU + `MaxPool2d(1, 4)` | `(T, 10, 16)` | Time-preserving freq reduction |
| Front-end 2 | `Conv2d(16 -> 24, 3x3, pad=1)` + BN + ELU + `MaxPool2d(1, 5)` | `(T, 2, 24)` | Collapses mel axis to 2 bins |
| Front-end 3 | `Conv2d(24 -> 96, 1x2)` + BN + ELU | `(T, 96)` | Time-major layout for SIMD |
| TCN backbone | 9 residual blocks, dilations `2^0 .. 2^8` (`1 .. 256`) | `(T, 96)` | ~40 s symmetrical receptive field |
| Output head | `Conv1d(96 -> 2, k=1)` + Sigmoid | `(T, 2)` | `[p_beat(t), p_downbeat(t)]` |

Each TCN residual block computes:
`DWConv1d(96, k=5, dilation=d) -> BN -> ELU -> PWConv1d(96 -> 96, k=1) -> BN -> ELU -> Dropout(0.12) -> PWConv1d(96 -> 96, k=1) -> BN -> ELU + residual`.

### Offline training & scaling sweep

- **Training corpus:** `4,518` clips (`2,822` 40-second osu! clips across `2,654` maps + `698` Ballroom tracks + `998` GTZAN tracks, with valid-length loss masking on 30-second tracks). Strict song-level 90/10 train/val split.
- **Class balancing:** `3/4` and compound clips oversampled `3x` in training batches.
- **Target widening:** Ground-truth beat and downbeat frames receive `1.0`, with adjacent `±20 ms` frames set to `0.5`.
- **Augmentations:** Random 30s crop, GPU tempo time-stretch (`0.85x .. 1.18x` via linear interpolation on mel and targets), gain jitter (`0.88x .. 1.12x`), Gaussian noise (`std = 0.05`), and SpecAugment (2–7 mel-band masking + 15–60 frame time masking) to force reliance on harmonic and vocal cues alongside drums.
- **Optimization:** Positive-weighted BCE (`pos_weight = 4.0` beat, `10.0` downbeat), AdamW (`lr = 3e-3`, `wd = 1e-3`), cosine annealing, `bf16` mixed precision on an RTX 5070.

Architecture sweep on the song-level validation split (raw peak-picking F1 within `±40 ms`, before periodicity decoding):

| Architecture | Params | Int8 size | Val Beat F1 (fp32 / int8) | Val Downbeat F1 (fp32 / int8) |
|---|---:|---:|---:|---:|
| `std_32_8b` (standard `k=3`) | 39,722 | 38.8 KB | 89.3% / 89.4% | 58.7% / 58.7% |
| `std_48_9b` (standard `k=3`) | 91,802 | 89.7 KB | 91.5% / 91.5% | 66.3% / 66.3% |
| `dw_64_9b` (depthwise `k=5`) | 88,906 | 86.8 KB | 92.5% / 92.5% | 71.7% / 71.7% |
| **`dw_96_9b` (depthwise `k=5`, osu! only)** | **186,794** | **182.4 KB** | 93.2% / 93.1% | 76.9% / 76.9% |
| **`dw_96_9b` (+ Ballroom + GTZAN, shipped)** | **186,794** | **182.4 KB** | **92.9% / 92.9%** | **78.2% / 78.1%** |

Adding Ballroom (`698` tracks) and GTZAN (`998` tracks) raised non-osu! validation Beat F1 from `71.5%` to `89.5%` (`+18.0%`) and Downbeat F1 from `42.2%` to `66.3%` (`+24.1%`) while also lifting osu! exact BPM (`87.0% -> 88.2%`) and variable-BPM recall (`55.6% -> 62.2%`). Depthwise-separable blocks beat standard convolutions at equal parameter count (`dw_64_9b` gained `+5.4%` downbeat F1 over `std_48_9b`). `dw_96_9b` sits at the browser Pareto knee: doubling size again (`dw_128_9b`, ~330 KB) doubles WASM latency for `< 0.5%` beat F1 gain.

### Folding, quantization, and Rust runtime

- Every `BatchNorm2d` and `BatchNorm1d` folds algebraically into its preceding convolution weights and biases before export.
- Each layer is quantized per output channel to symmetric `i8` (`scale[o] = max(|w[o]|) / 127.0`) and packed into `crates/tempo-core/src/tcn_weights.bin` (`200,460` bytes including header, `f32` scales, and `f32` biases), embedded via `include_bytes!`.
- At runtime, weights dequantize once per layer and feature maps stay in time-major `(T, 96)` order so both depthwise (`[5, 96]` transposed) and pointwise (`[96, 96]`) loops vectorize contiguously.
- Unit test `tcn::tests::rust_tcn_matches_pytorch_parity_vector` enforces `< 2e-3` max absolute error between Rust and folded-int8 PyTorch across mel, beat, and downbeat outputs.

### Decoding & transient snapping

1. **Periodicity BPM:** Computes mean-centered autocorrelation of `p_beat(t)` over `[min_bpm, max_bpm]`, refines around the top peak and median inter-beat interval via weighted circular phase coherence (`0.05` then `0.01` BPM steps), and snaps to the nearest integer within `0.07 BPM` when coherence stays within `99%`.
2. **Candidate rows 2–3:** Ranks `0.5x`, `2x`, and `2/3x` (compound) re-interpretations by continuous beat-curve autocorrelation without changing rank #1.
3. **Section segmentation:** Sliding 14s windows (6s hop) over beat peaks separate steady sections from rubato/unsteady bridges, despeckle 1-window glitches, absorb brief edges (`<= 18s`) and phase-locked breakdowns (`±35 ms`), and collapse single-steady tracks to full-song analysis.
4. **Local transient snap (`offset::snap_offset_to_transient`):** Because the 1024-sample STFT window centers ~23 ms past frame start, the raw neural beat phase sits early relative to decoded PCM waveform attacks. Scanning waveform leading-edge slopes strictly within `[-15 ms, +45 ms]` locks the offset onto the physical attack without risking an offbeat jump.

## 2. Beat-synchronous meter classifier (`meter.rs`, `meter_model.rs`)

### Features (96 dimensions)

Extracted over the winning beat grid (aligned to waveform-peak phase so features match training distribution):

- `[0..60]`: Lags `1..=12` mean-centered Pearson autocorrelation across 5 beat-synchronous channels: onset accent, low/mid/high log attack energy (2048-pt FFT: `30–160 Hz`, `160–2000 Hz`, `2–10 kHz`), and 12-bin chroma cosine-distance novelty (4096-pt FFT).
- `[60..72]`: 12-bin sub-beat onset strength phase histogram (`lcm(2, 3, 4) = 12`, separating `1/2`, `1/4`, and `1/3, 2/3` subdivisions).
- `[72..84]`: 12 summary scalars (triplet flag, triplet/duple log-ratio, normalized `log(bpm/120)`, 3 channel-active flags, 5 channel lag `2..=6` peaks, mean lag-3 minus lag-4 contrast).
- `[84..96]`: 12-bin sub-beat positive RMS attack flux profile, capturing soft hi-hat/guitar/piano triplets missed by discrete onset peak-picking.

### Model & 5-fold CV comparison

A `96 -> 64 (ReLU) -> 32 (ReLU) -> 3` MLP (`8,387` params, ~33 KB `f32`, stack-only inference `< 0.05 ms`), trained on `4,851` combined songs (`1,754` osu!, `698` Ballroom, `2,399` Meter2800 `four`/`three`) with class weights `[1.0, 1.0, 4.0]`, sample weight `0.5` on Meter2800, marginal log-likelihood `-log(p(3/4) + p(6/8))` on Meter2800's coarse `three` class (`3/4` + `6/8` grouped), AdamW (`wd = 0.05`, 250 epochs), dropout `(0.30, 0.20)`, and Gaussian input jitter (`0.05`).

5-fold song-level CV comparison (exact 3-class osu! + Ballroom + general-music Meter2800 binary `four` vs `three`):

| Model / Dataset | Coverage | Overall Acc | Macro-F1 | 4/4 F1 | 3/4 F1 | 6/8–12/8 F1 | Meter2800 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous DSP heuristic (osu! 1,754, all) | 57.0% | 51.2% | 50.2% | 68.0% | 42.1% | 40.4% | — |
| Previous DSP heuristic (osu! 1,754, committed) | 57.0% | 89.9% | 65.5% | 95.1% | 49.7% | 51.7% | — |
| MLP 96-dim (`64-32`, osu! only, 1,754 songs) | 97.0% | 95.0% | 76.4% | 98.0% | 73.0% | 58.3% | — |
| MLP 96-dim (`64-32`, osu! + Ballroom, 2,452 songs) | 96.5% (`@0.65`) | 95.0% (`96.2%` `@0.65`) | 79.2% | 97.6% | 86.7% | 53.2% | 84.1% (zero-shot) |
| **MLP 96-dim (`64-32`, + Meter2800, 4,851 songs)** | **95.6%** (`@0.65`) | **95.2%** (`96.5%` `@0.65`) | **79.3%** | **97.7%** | **87.7%** | **52.5%** | **90.0%** |

Adding Ballroom (`175` real `3/4` waltzes) and Meter2800 (`2,399` GTZAN/FMA/MagnaTagATune tracks) boosted `3/4` F1 by `+14.7%` over osu!-only (`73.0% -> 87.7%`), lifted general-music accuracy from `84.1%` to `90.0%` (`+5.9%`), and raised committed accuracy on the 299 unseen osu! packs from `93.4%` to `95.1%` at the exact same `33 KB` footprint. Larger ensembles (`3x(64-32)`, `98 KB`) added `+0.3%` macro-F1 for 3x the size.

## 3. Holdout benchmarks

### DSP vs `dw_96_9b` on 299 unseen ranked pack maps (`S1400–S1910`)

| Metric | DSP + Meter MLP | **`dw_96_9b` + Meter MLP** | Delta |
|---|---:|---:|---:|
| Constant-BPM 1-section stability (`216` maps) | 96.8% | **99.1%** | +2.3% |
| BPM octave family (`1x`, `2x`, `0.5x`) | 97.7% | **99.5%** | +1.8% |
| BPM exact (`±0.5 BPM`) | 84.7% | **90.7%** | +6.0% |
| Offset within `±40 ms` (transient-snapped) | 83.1% | **91.3%** | +8.2% |
| Variable-BPM multi-section recall (`15` maps) | 46.7% | **53.3%** | +6.6% |

### Large strict holdout: 1,000 unseen osu! beatmaps

Evaluated with `tempo-cli --sections --duration 300` on `700` strictly held-out songs (excluded from both TCN and meter training) plus `300` unseen pack maps (`168 ms/song` wall time across 16 threads):

- **BPM octave family:** `98.5%` (`719/730` constant-BPM maps)
- **BPM exact:** `88.2%` (`644/730`, up from `87.0%`)
- **Offset within `±40 ms`:** `93.3%` (`601/644`)
- **Constant-BPM 1-section stability:** `97.3%` (`710/730`)
- **Variable-BPM multi-section recall:** `62.2%` (`28/45`, up from `55.6%`)
- **Time signature (`563` labeled maps):** `92.2%` coverage (`519/563`), `97.9%` committed accuracy (`99.4%` precision on `4/4`)

## Known limitations

- **3:2 compound cross-rhythms:** On some `12/8` tracks (e.g. `120 BPM` swung compound), the beat tracker locks onto `180 BPM` (`3/4`) and surfaces `120 BPM` in rows 2–3 (`Compound 2/3x`) rather than auto-demoting (unconditional `2/3` demotion false-triggers on `4/4` tracks `>= 135 BPM`).
- **Variable-BPM recall (`55.6%`):** Brief tempo changes (`< 15s`) and subtle gradual accelerandos can collapse into a single section.
- **Rare and odd meters:** Only `4/4`, `3/4`, `6/8`, and `12/8` are modeled; `5/4` and `7/8` had `< 12` training examples.
- **MP3 encoder delay vs lossless audio:** `symphonia` preserves ~23–25 ms LAME MP3 padding whereas lossless FLAC/WAV and browser Web Audio strip it; local transient snapping aligns offsets to the decoded PCM waveform in both environments.
