# AGENTS.md

This file provides guidance to AI coding agents (Codex, Claude Code, etc.) when working with code in this repository.

## What this is

A cross-platform, GPL-3.0-licensed Rust tempo/BPM, beat-offset, and
time-signature detector, originally based on Bram van de Wetering's report
(`original-paper/report.pdf`, 2016) and `original/FindTempo_standalone.cpp`
(also GPL, depends on `aubio`), plus Nathan Stephenson's evaluation paper
(`original/doc/syslab-version/paper.tex`).

For tracks `>= 10s`, the primary path is now a pure-Rust folded-`int8` dilated
depthwise-separable 1D-TCN (`tcn.rs` + `tcn_weights.bin`, ~196 KB) for beat
tracking, BPM, and multi-section detection, paired with local waveform
transient snapping (`offset.rs`) and a baked-in 96-dim beat-synchronous MLP
(`meter.rs` + `meter_model.rs`) for time signature estimation. The DSP onset
and gap-confidence pipeline (`onset.rs`, `interval.rs`, `gapdata.rs`,
`bpm.rs`, `sections.rs`) remains as the fallback for short clips (`< 10s`),
low neural coherence, or direct `calculate_bpm` calls. The "Notes on fidelity"
section of `README.md` documents the DSP deviations.

## Commands

```sh
# Build the CLI (release)
cargo build --release -p tempo-cli

# Run all tests (unit + end-to-end + real-song regression)
cargo test --workspace

# Run a single test
cargo test -p tempo-core some_test_name
cargo test -p tempo-cli some_test_name

# What CI runs (rust-ci.yml) — run these before considering work done
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Analyze a file
cargo run --release --bin tempo-cli -- <file> [--min-bpm 40] [--max-bpm 260] [--start 0] [--duration 60] [--json] [--no-subharmonic-preference] [--sections]
cargo run --release --bin tempo-cli -- batch <folder> --out results.csv [--json]

# osu!-map ground-truth evaluation (local tool, not in CI — needs .osz files in osu-maps/, gitignored)
cargo run --release --bin osu_eval -- osu-maps --out report.csv
cargo run --release --bin osu_eval -- osu-maps --table
```

`cargo fmt` uses `rustfmt.toml` (2021 edition default settings, no
overrides beyond that). Real-song regression tests
(`crates/tempo-cli/tests/real_songs.rs`) reference copyrighted MP3
fixtures that aren't committed; they skip automatically when absent, so a
green `cargo test` locally without the fixtures doesn't exercise that net.

## Architecture

Three-crate workspace, split so the algorithm also compiles to WebAssembly:

- **`crates/tempo-core`**: the pure algorithm. No file I/O, no threads, no
  platform dependencies beyond `rustfft`. Takes mono `f32` PCM + sample
  rate, returns BPM/offset/fitness candidates. The web app decodes with the
  Web Audio API and hands PCM to this crate compiled to WASM — don't add I/O
  or threading here even if it would simplify something in `tempo-cli`.
- **`crates/tempo-wasm`**: wasm-bindgen bindings. `web/` runs them in a Web
  Worker and calls `analyze_sections` by default. `osu_eval` calls
  `detect_with_onsets`, so it does not cover the section path.
- **`crates/tempo-cli`**: native CLI. Decodes audio with `symphonia` (pure
  Rust, no system libs) and calls into `tempo-core`. Also hosts the
  `osu_eval` second binary (`src/bin/osu_eval.rs`) used for ground-truth
  calibration against osu! beatmapsets.

### `tempo-core` pipeline (`src/lib.rs` orchestrates; each stage is a module)

0. **`tcn.rs` + `tcn_weights.bin`** — primary neural beat tracker for audio
   `>= 10s`: resamples to 22.05 kHz, computes a 40-band 50 Hz log-mel
   spectrogram, runs the BN-folded per-channel `int8` depthwise-separable
   dilated 1D-TCN (`dw_96_9b`, 9 blocks, dilations `1..=256`, ~196 KB), and
   decodes BPM, offset, and multi-section boundaries via beat-curve
   autocorrelation and circular phase coherence. Snaps offsets locally within
   `[-15ms, +45ms]` via `offset::snap_offset_to_transient` and surfaces
   `0.5x`, `2x`, and `2/3x` compound alternatives in rows 2–3. Falls back to
   the DSP stages below when `< 10s` or coherence is low.
1. **`onset.rs`** — complex-domain onset detection: FFT-based phase
   prediction per bin, prediction-error sum as the onset detection
   function (ODF), median-adaptive peak-picking with sub-hop parabolic
   refinement. Rewritten, not ported (the reference delegates to `aubio`);
   has no whitening, log compression or silence gate. Validated against
   synthetic click tracks, not against `aubio`'s numeric output.
2. **`interval.rs`** — coarse-to-fine scan over the interval range implied
   by `[min_bpm, max_bpm]`: coarse pass every 10th interval, then refines
   around promising peaks. Calls into `gapdata.rs` to score each candidate
   interval and `polyfit.rs` to fit the bias curve that is subtracted from
   the scores. The fit is against BPM, not interval length.
3. **`gapdata.rs`** — gap-confidence scoring: histograms onset strengths
   wrapped modulo a candidate interval, scores concentration via a
   Hamming-windowed area-under-peak. This is the core fitness metric the
   whole scan is built on.
4. **`bpm.rs`** — top-level BPM detection: runs the interval scan,
   deduplicates near-identical/octave candidates, snaps near-integer BPMs,
   re-checks close top-2 candidates at full precision (minus a uniform noise
   floor), returns top 3. Also where the beyond-reference passes live:
   subharmonic preference (1/3 triplet-feel correction), harmonic-ratio
   demotion (4:3 secondary percussion), 3:2 flip correction, 3:2 compound
   demotion, and octave preference (1/2, for when the scan locked the
   subdivision layer) — see `README.md` for the specific
   failure modes each one fixes and why they're gated the way they are
   (these gates exist because naive versions caused regressions on other
   songs; don't loosen them without re-running the real-song and osu-eval
   suites). `OCTAVE_DOMINANCE_RATIO` in particular looks absurdly high at
   2.6 — it is high because the two classes it separates were measured to
   OVERLAP (a song needing correction at 1.575, one that must not be
   touched at 1.585), so the pass is designed to abstain on everything but
   the unambiguous tail (a separate, looser 1.6 gate applies above 205 BPM).
   Lowering it will wrongly halve correct tempos; the comment on the
   constant carries the full measurement table.
5. **`offset.rs`** — beat-offset detection per BPM candidate: waveform
   leading-edge energy (not onset voting) determines beat phase, which is
   what keeps offset correct on dense/quiet mixes where few onsets survive
   peak-picking.
6. **`meter.rs`** / **`meter_model.rs`** — experimental time-signature
   estimation (3/4, 4/4, 6/8, 12/8): a 96-dim beat-synchronous feature vector
   scored by a small MLP with generated weights. Reports `"unknown"` rather
   than guessing when no channel is periodic or the best class probability is
   below 0.65. See `docs/meter-estimation.md`.
7. **`sections.rs`** — variable-tempo support (`detect_sections`): coarse BPM
   scan over 16s sliding windows, merge of matching windows, then the full
   BPM/offset/meter pipeline on each steady section.
8. **`window.rs`** — shared Hamming window helper used by `gapdata.rs`.

`DetectionContext` (from `detect_with_onsets`) threads whether a triplet pass
(3:1 or 3:2 compound) fired through to meter estimation, so a triplet-feel song
gets 6/8/12-8 notation instead of simple-meter notation.

### Known, documented limitations (don't "fix" without reading the README first)

- Offset has a systematic bias vs. human mapper ground truth (~+2ms sharp
  transients to ~+27ms soft transients) — both estimators center on a
  transient's full rise, humans mark perceived attack.
- Beat/offbeat ambiguity when the strongest transient layer runs on the
  offbeat — every local estimator locks the offbeat grid instead.
- These are tracked/quantified via `osu_eval`, not synthetic tests — the
  offset error distribution across many real maps is what calibrates
  confidence, not a handful of fixtures.

## Testing strategy (why three layers exist)

- **Unit tests** per module (polyfit, gap confidence, interval scanning,
  BPM candidate selection, offset detection, onset detection) — fast,
  deterministic, test the math in isolation.
- **`crates/tempo-core/tests/end_to_end.rs`** — synthetic click tracks with
  known BPM/offset, run through the full `detect()` pipeline. Tolerances
  are looser than unit tests because onset-detection jitter is included.
- **`crates/tempo-cli/tests/real_songs.rs`** — runs the compiled CLI binary
  against real tracks with user-confirmed ground truth (from external
  knowledge, not derived from this tool). This is the primary regression
  net for algorithm changes: synthetic fixtures can't reproduce real-music
  pathologies (triplet swing, busy secondary percussion, near-flat
  beat-level accents). Fixtures are gitignored (copyrighted); tests skip
  when absent rather than failing, so treat a pass on a fixture-less
  checkout as "didn't run," not "passed."

When changing anything in `bpm.rs`'s post-processing passes or
`offset.rs`, run both the real-song suite (if you have local fixtures) and
`osu_eval` against `osu-maps/` before considering the change validated —
unit and end-to-end tests alone have historically not been enough to catch
regressions on real music.

## Offline Training & Evaluation Scripts (`training/`)

Reusable scripts for retraining the neural beat tracker (`dw_96_9b`), the
96-dim meter MLP (`meter_model.rs`), and benchmarking unseen osu! packs live in
`training/` (requires Python 3.10+, `numpy`, `torch` with CUDA recommended, and
`ffmpeg` on PATH; keep `.npz` caches, `.pt` checkpoints, and audio datasets out
of git):

```sh
# 1. Build mel + beat/downbeat cache from WAVs + .beats files (e.g. Ballroom, GTZAN)
python training/train_tcn.py build-beats --audio-dir <wav_dir> --beats-dir <beats_dir> --out cache.npz

# 2. Fold BatchNorm, quantize per-channel int8, and export tcn_weights.bin
#    Prints the parity vector for tcn::tests::rust_tcn_matches_pytorch_parity_vector.
python training/train_tcn.py export --ckpt tcn_dw_96_9b.pt --out crates/tempo-core/src/tcn_weights.bin

# 3. Retrain and export the 96 -> 64 -> 32 -> 3 meter MLP
#    Generate JSONL rows with `tempo-cli --meter-features <audio>`.
python training/train_meter.py --jsonl osu.jsonl ballroom.jsonl --marginal-jsonl meter2800.jsonl --out crates/tempo-core/src/meter_model.rs

# 4. Benchmark tempo-cli --sections against osu! pack .zip files
python training/bench_packs.py --packs-dir osu-maps
```

After re-exporting `tcn_weights.bin` or `meter_model.rs`:
1. Update the parity vector in `crates/tempo-core/src/tcn.rs` if `tcn_weights.bin` changed.
2. Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace --release`.
3. Rebuild the committed WASM bundle (`cd web && npm run wasm:build`) and re-run `training/bench_packs.py`.
