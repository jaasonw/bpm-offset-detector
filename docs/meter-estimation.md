# Meter (time signature) estimation

Status: **experimental**. The meter stage estimates the beats-per-bar
grouping of a song after BPM and offset detection. It is a heuristic
hint, not ground truth — meter estimation from audio is an open research
problem, and even good systems make mistakes on syncopated or
weakly-accented music.

Only the beats-per-bar *grouping* is estimated. The possible results are 4/4,
3/4, 6/8, 12/8 and `"unknown"`. The denominator is notational, not acoustic:
4/4 vs 2/2 cannot be distinguished from audio alone, and 2/4 is reported as
4/4.

## Origin

This feature does **not** come from the reference paper. The paper
(*Non-causal Beat Tracking for Rhythm Games*, Bram van de Wetering,
2016) covers only onset extraction, BPM estimation, and offset
estimation — a full-text search finds zero mentions of "meter" or "time
signature", and its output is strictly a BPM/offset pair. The reference
C++ has no meter code. The first version was a hand-written autocorrelation
heuristic (Tasks 14 and 15 in the implementation plan). A small neural network
replaced its scoring. The heuristic's feature channels remain as model inputs.

For orientation, the component origins across the whole pipeline ("Report" is
van de Wetering 2016; the README's "Notes on fidelity" section has the
details):

| Component | Origin |
|---|---|
| Neural beat tracker (`tcn.rs`, `dw_96_9b` int8 TCN) | **Custom** (primary path for audio `>= 10s`) |
| Onset detection function (complex domain) | Reference C++, via `aubio` — reimplemented (DSP fallback & meter features) |
| Onset threshold | Report §3.2.2 (DSP fallback) |
| Interval scan, gap confidence, constant-weight voting | Report §3.3 (DSP fallback) |
| Fitness normalization | Report §3.3.1 — **modified** (DSP fallback; fitted against BPM) |
| Offset *initial* phase estimate | Report §3.4.1 — **replaced** by TCN + local `compute_slopes` transient snap |
| Offset "off-beat reduction" (`adjust_for_offbeats`) | Report §3.4.2 (DSP fallback) |
| Wider BPM range (40–260), gapless MP3 decoding | Custom |
| 3:1, 3:2, 4:3 and 2:1 ranking passes | Custom (DSP fallback) |
| Tempo sections | Custom (TCN rolling IBI + DSP fallback) |
| **Meter estimation** | **Custom, entirely** (`meter.rs` + `meter_model.rs`) |

## How it works

The meter stage runs after BPM/offset detection and receives three
inputs: the **beat grid** (beat positions implied by the winning BPM +
offset), the **onsets** (positions + strengths), and a **triplet_feel
flag** (whether the 3:1 pass or the 3:2 compound pass fired during BPM
detection). It needs at least 8 beats, otherwise it returns no estimate.

### Step 1 — Extract 96 beat-synchronous features

`extract_meter_features` builds this vector:

| Index | Content |
|---|---|
| 0–59 | Mean-centered autocorrelation at lags 1–12, for 5 channels |
| 60–71 | Onset strength by phase within the beat, in 12 bins |
| 72–83 | Summary values: triplet flag, triplet/duple ratio, BPM, active-channel flags, channel peaks, lag-3 vs lag-4 contrast |
| 84–95 | Waveform attack energy by phase within the beat, in 12 bins |

The 5 autocorrelation channels are:

1. **Onset accent**: sum of onset strengths within ±8% of the beat interval.
   Falls back to waveform leading-edge slopes when strengths are uniform.
2. **Low, mid and high attack energy** (3 channels): a beat-centered
   2048-sample FFT split into 30–160 Hz, 160–2000 Hz and 2000–10000 Hz, then
   log-compressed. This separates kick, snare and hat patterns even when
   broadband loudness is flat.
3. **Harmonic change**: beat-to-beat cosine distance between 12-bin chroma
   vectors from a 4096-sample FFT. It rises when the chord changes.

A channel with almost no variation is treated as inactive.

### Step 2 — Abstain on unstructured audio

If no channel is active, or no channel reaches an autocorrelation of 0.25
(`MIN_CHANNEL_PEAK`) at lags 2, 3, 4 or 6, report `"unknown"`. This stops the
model from assigning a meter to noise or identical clicks.

### Step 3 — Classify

`predict_meter_probs` runs a 96 → 64 → 32 → 3 MLP. The three classes are 4/4,
3/4 and compound (6/8 or 12/8). The weights in `meter_model.rs` were trained
offline using [`training/train_meter.py`](../training/train_meter.py) (datasets
are kept outside this repository).

### Step 4 — Abstain on a weak winner

If the best class probability is below **0.65** (`CONFIDENCE_FLOOR`), report
`"unknown"` (`beats_per_bar: 0`). Otherwise that probability is the reported
confidence.

### Step 5 — Ambiguity flag

If the second class has at least 45% of the winner's probability
(`AMBIGUITY_RATIO`), the estimate is marked `ambiguous`.

### Step 6 — Map to notation

Rules after the model can still change the label:

- A 4/4 result becomes 6/8 or 12/8 when triplet subdivisions are present
  (`triplet_feel`, or onsets between beats clearly favor 1/3 and 2/3 over
  1/2). It becomes 12/8 when lag 4 is stronger than lag 2, otherwise 6/8.
- A 3/4 result becomes 6/8 when the onset accent channel is clearly stronger
  at lag 6 than at lag 3.
- A compound result becomes 3/4 when there is no triplet evidence and lag 3
  is strong. Otherwise it becomes 12/8 or 6/8 by the same lag-4 comparison.

## Accuracy

- **5-fold song-level CV** (4,851 songs: 1,754 osu! + 698 Ballroom + 2,399
  Meter2800): `95.2%` overall accuracy on exact-label osu! + Ballroom (`96.5%`
  at `0.65` threshold / `95.6%` coverage), `79.3%` macro-F1 (`4/4` F1 `97.7%`,
  `3/4` F1 `87.7%`, `6/8–12/8` F1 `52.5%`), and `90.0%` binary accuracy on
  Meter2800 (`+5.9%` over zero-shot).
- **299-map unseen pack holdout** (`179` labeled constant-BPM maps): `91.1%`
  coverage (`163/179`), `95.1%` committed accuracy (up from `93.4%` osu!-only).
- **1,000-map strict unseen holdout** (`563` labeled constant-BPM maps):
  `92.2%` coverage (`519/563`), `97.9%` committed accuracy (`99.4%` precision
  on `4/4`, up from `96.4%` before Ballroom + Meter2800).

See [`docs/architecture-ml.md`](architecture-ml.md) for the full ML pipeline,
ablations, and beat-tracker evaluation. Use `osu_eval` to compare estimates
with mapper data, and read the caveat below first.

## Ground-truth caveat (osu! maps)

When evaluating against osu! maps, note that the mapper's meter is the
weakest of the three ground truths: the osu! editor defaults meter to 4
and some mappers never change it, and swung songs are often notated as
plain 4/4 with the beat snap divisor handling the swing. BPM and offset
are what mappers had to get right for the map to be playable; meter is
frequently a default.
