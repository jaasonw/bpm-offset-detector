# Meter (time signature) estimation

Status: **experimental**. The meter stage estimates the beats-per-bar
grouping of a song after BPM and offset detection. It is a heuristic
hint, not ground truth — meter estimation from audio is an open research
problem, and even good systems make mistakes on syncopated or
weakly-accented music.

Only the beats-per-bar *grouping* is estimated (2, 3, 4, or 6, plus
compound 6/8 and 12/8 labeling when triplet subdivisions are detected).
The denominator is notational, not acoustic: 4/4 vs 2/2 and 6/8 vs 3/4
cannot be distinguished from audio alone.

## Origin

This feature does **not** come from the reference paper. The paper
(*Non-causal Beat Tracking for Rhythm Games*, Bram van de Wetering,
2016) covers only onset extraction, BPM estimation, and offset
estimation — a full-text search finds zero mentions of "meter" or "time
signature", and its output is strictly a BPM/offset pair. The reference
C++ has no meter code. The meter stage was added later as an experiment
(Task 14 in the implementation plan), and the autocorrelation scoring
(Task 15) is a custom design.

For orientation, the component origins across the whole pipeline:

| Component | Origin |
|---|---|
| Onset detection (complex-domain ODF) | Paper §3.2 (reimplemented — the C++ delegated to aubio) |
| BPM scan, gap-confidence, constant-weight voting | Paper §3.3 (faithful port) |
| Offset "off-beat reduction" (`adjust_for_offbeats`) | Paper §3.4.2 (kept) |
| Offset *initial* phase estimate | Paper §3.4.1 — **replaced** by the slopes scan |
| Wider BPM range (40–260), gapless MP3 decoding | Custom |
| /3 subharmonic preference, 4:3 demotion, 3:2 promotion | Custom (driven by real-song regression tests) |
| **Meter estimation, including the autocorrelation scoring** | **Custom, entirely** |

## How the heuristic works

The meter stage runs after BPM/offset detection and receives three
inputs: the **beat grid** (beat positions implied by the winning BPM +
offset), the **onsets** (positions + strengths), and a **triplet_feel
flag** (whether the /3 subharmonic flip fired during BPM detection).

### Step 1 — Extract three beat-synchronous channels

For every beat on the grid, three complementary signals are computed:

1. **Onset accent** (`beat_accents`): sum of onset strengths within ±8%
   of the beat interval (falling back to waveform leading-edge slopes
   when onset strengths are uniform). Channels with relative spread
   (`std / |mean|`) below 3% are treated as flat and excluded.
2. **3-band attack energy**: a beat-centered 2048-sample Hann-windowed
   FFT split into low (30–160 Hz, kick/bass), mid (160–2000 Hz,
   snare/body), and high (2000–10000 Hz, hats/crashes), gain-normalized
   and log-compressed. This separates kick/snare/crash patterns even on
   brickwalled mixes with flat broadband loudness.
3. **Harmonic novelty**: a 4096-sample beat-sustain FFT mapped to a
   12-bin L2-normalized chroma vector, then converted to beat-to-beat
   cosine distance `1 - dot(chroma[k], chroma[k-1])`. Chord changes
   spike at bar boundaries regardless of whether the same chord repeats
   every bar.

### Step 2 — Pearson autocorrelation at four candidate lags

For each active channel and candidate grouping `g ∈ {2, 3, 4, 6}`,
compute the mean-centered Pearson autocorrelation at lag `g` (normalized
by overlapping window energies so all lags stay on equal footing
regardless of clip length). Raw lag-12 is excluded because 4-bar chord
progressions in 3/4 and 3-bar phrases in 4/4 otherwise false-trigger it;
12/8 is instead produced from `g=4` with triplet subdivisions.

### Step 3 — Peak-weighted channel combination

Active channels are averaged with weights `0.1 + max_g R_c(g)` so an
informative channel (such as chroma on flat-loudness piano) is not
drowned out by a flat channel, while pure noise stays near zero.

### Step 4 — Divisor-corrected winner selection

Start from the highest-scoring lag. If a proper divisor (`d < g` and
`g % d == 0`) scores within the composite margin (`0.01` for lag-4 over
lag-2; `0.12` for lag-6 over lag-2/3) of the winner, demote to the
highest-scoring such divisor. Composite groupings (4 and 6) must add
real structure beyond their divisors to win.

### Step 5 — Abstain if the winner is weak

If the winning score is below **0.3** (`CONFIDENCE_FLOOR`), report
`"unknown"` (`beats_per_bar: 0`) instead of guessing.

### Step 6 — Ambiguity flag

If a *different* grouping family (not a multiple of the winner) scored
≥ 80% as well (`AMBIGUITY_RATIO`), the estimate is marked `ambiguous`.

### Step 7 — Map to notation (with direct triplet check)

- `g=2 → "2/4"`, `g=3 → "3/4"`, `g=4 → "4/4"`, `g=6 → "6/8"`
- **Compound refinement**: when either the BPM stage's `/3` flip fired
  (`triplet_feel`) or inter-beat onsets cluster at 1/3 and 2/3 of the
  beat at >2× the density of 1/2 (`has_triplet_subdivision`), `g=2`
  reports `"6/8"` and `g=4` reports `"12/8"`.

## Failure modes (observed on real maps)

| Symptom | Cause |
|---|---|
| 4/4 reported as 12/8 | Step 4: lag-12 beat lag-4 by >0.05 via phrase-structure bonus on top of harmonic leakage |
| 4/4 reported as 6/8 | Same, at lag 6 — a 6-beat phrase cycle outscored the 4-beat bar |
| 4/4 reported as 2/4 | No strong 4-beat cycle in the accents; strong-weak-strong-weak reads as 2. Musically defensible; differs from mapper convention |
| "unknown" on most pop | Step 5: accents too flat — honest abstention |

## Proposed improvement (pending)

**Incremental scoring.** Autocorrelation has harmonic accumulation: a
4/4 accent pattern scores at lag-4 *and* at lag-12. The fix is to make
each composite lag earn its size over its own divisors:

```
inc(4)  = score(4) − score(2)
inc(6)  = score(6) − max(score(2), score(3))
inc(12) = score(12) − max(score(2), score(3), score(4), score(6))
```

A larger grouping only wins if its increment over its divisors clears a
margin — it must add *real* structure, not just inherited harmonic
leakage. Confidence becomes the increment (better calibrated than the
raw score: barely-over-floor commits become abstentions). The margin
would be tuned on per-lag score diagnostics across the real-map
regression set.

## Ground-truth caveat (osu! maps)

When evaluating against osu! maps, note that the mapper's meter is the
weakest of the three ground truths: the osu! editor defaults meter to 4
and some mappers never change it, and swung songs are often notated as
plain 4/4 with the beat snap divisor handling the swing. BPM and offset
are what mappers had to get right for the map to be playable; meter is
frequently a default.
