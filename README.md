# tempo

Find BPM, exact beat offset, tempo changes, and time signature for any song in seconds. Built for rhythm game mappers (osu!, StepMania, Etterna, Quaver) and anyone who needs a tight beat grid.

Open source under GPL-3.0. Runs natively as a CLI or in the browser with WebAssembly.

## Built for mapping

- **Tight beat offset.** Aligns the first beat to the audio transient. A waveform view and metronome player let you zoom in, hear the grid, and nudge BPM or offset by 1ms before opening your editor.
- **Acoustic and drumless tracks.** A neural beat tracker follows melody and harmony too, so soft piano, guitar, and vocal intros stay on beat.
- **Automatic section detection.** Finds tempo changes and rubato bridges across the full song (`--sections`, default on the web).
- **Time signature estimates.** Detects `4/4`, `3/4`, `6/8`, and `12/8`, and reports `unknown` when rhythm is unclear.
- **Private and instant.** Runs locally in your browser inside a ~761 KB WebAssembly module with no server upload or account.

## How it works

For audio `>= 10s` (`crates/tempo-core/src/tcn.rs`):

1. Convert the audio to mono and build a compact frequency map at 50 frames per second.
2. Run a neural network (~196 KB of compressed weights) to score how likely each frame is a beat.
3. Measure the repeating spacing of those beats to find BPM and split tempo changes or unsteady bridges. Snap the offset within `[-15ms, +45ms]` onto the waveform attack (`offset.rs`). Rows 2 and 3 offer half-time (`0.5×`), double-time (`2×`), and compound (`2/3×`) alternatives.
4. Measure beat-by-beat rhythm and chord changes (`meter.rs`), then run a second neural network (~33 KB, `meter_model.rs`) to estimate the time signature. See [`docs/meter-estimation.md`](docs/meter-estimation.md).

Short clips (`< 10s`) and unclear audio fall back to the classic onset and histogram detector (`onset.rs`, `interval.rs`, `gapdata.rs`, `bpm.rs`). For full model architecture, training details, and ablations, see [`docs/architecture-ml.md`](docs/architecture-ml.md).

## Performance

Tested on 1,000 osu! beatmaps never used during training

- **BPM:** `87.0%` exact (`638/733`), and `98.6%` exact, half, or double (`723/733`)
- **Beat offset:** `92.9%` within ±40ms of the mapper's timing (`593/638`)
- **Steady songs:** `98.5%` stay cleanly in one section with no false splits (`722/733`)
- **Tempo changes:** detects mid-song BPM shifts on `55.6%` of variable-BPM maps (`25/45`)
- **Time signature:** gives an answer on `93.0%` of songs (`518/557`) and is right `97.5%` of the time (`99.2%` on `4/4`)

## Quick start

### Web UI

```sh
cd web
npm install
npm run wasm:build   # builds crates/tempo-wasm into web/public/wasm/
npm run dev
```

We commit `web/public/wasm/*` so Vercel can deploy `web/` as a static site without a Rust toolchain. Run `npm run wasm:build` after any change to `tempo-core` or `tempo-wasm`.

### Native CLI

```sh
# Build release binary
cargo build --release -p tempo-cli

# Analyze a single file (add --sections for full-song variable-BPM detection)
target/release/tempo-cli <file> [--min-bpm 40] [--max-bpm 260] [--start 0] [--duration 60] [--sections] [--json]

# Batch analyze a folder
target/release/tempo-cli batch <folder> --out results.csv [--json]
```

## Workspace layout

- `crates/tempo-core`: pure Rust library with no file I/O or threads. Compiles to native and WebAssembly.
- `crates/tempo-cli`: command-line tool (pure-Rust audio decoding) plus the `osu_eval` evaluator.
- `crates/tempo-wasm`: WebAssembly wrapper around `tempo-core`.
- `web/`: Next.js static app running the WebAssembly module in a Web Worker.

## Testing & local evaluation

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

To evaluate against `.osz` beatmapsets placed in `osu-maps/` (gitignored):

```sh
cargo run --release --bin osu_eval -- osu-maps --table
```

## Credits & history

This project started from [`@nathanstep55/bpm-offset-detector`](https://github.com/nathanstep55/bpm-offset-detector) and Bram van de Wetering's [*Non-causal Beat Tracking for Rhythm Games*](original-paper/report.pdf). The original C++ and Python research code lives in [`original/`](original/). We replaced the primary beat detector with a pure-Rust neural tracker, added multi-section and time-signature estimation, and kept the classic detector as a fallback.
