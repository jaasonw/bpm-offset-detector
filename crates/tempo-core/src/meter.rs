//! Experimental time signature (meter) estimation.
//!
//! Given the beat grid (from BPM + offset), detected onsets, and raw mono PCM,
//! estimates how beats group into bars by combining three beat-synchronous
//! periodicity channels:
//!
//! 1. **Onset accent** — summed onset strengths near each beat (falls back to
//!    waveform leading-edge energy when onset strengths are uniform).
//! 2. **3-band attack energy** — log-compressed low (30–160 Hz), mid
//!    (160–2000 Hz), and high (2000–10000 Hz) FFT energy at each beat, which
//!    separates kick/snare/crash timbres even on flat-loudness mixes.
//! 3. **Harmonic change** — beat-to-beat 12-bin chroma cosine distance over the
//!    beat sustain window, which spikes on chord changes at bar boundaries.
//!
//! Each active channel is scored via mean-centered autocorrelation over
//! candidate groupings `g` in `{2, 3, 4, 6}` and combined with peak-weighted
//! averaging. Composite groupings must beat their proper divisors by an
//! explicit margin so harmonic leakage and phrase accents do not hijack simple
//! meters into 6/8 or 12/8.
//!
//! Only the beats-per-bar grouping is estimated (plus compound 6/8 and 12/8
//! labeling when triplet subdivisions are detected). Treat the output as a
//! hint, not ground truth.

use crate::offset::compute_slopes;
use crate::Onset;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

/// Candidate beat groupings evaluated (simple meters 2/3/4 and compound 6/8;
/// 12/8 is produced from a 4-beat grouping with triplet subdivisions rather
/// than raw lag-12, which otherwise false-triggers on 4-bar chord progressions
/// in 3/4 and 3-bar phrases in 4/4).
const GROUPINGS: [usize; 4] = [2, 3, 4, 6];

/// Minimum number of complete bars required before a grouping is scored.
const MIN_BARS: usize = 4;

/// Fraction of the beat interval on either side of a beat position within
/// which onsets count toward that beat's accent.
const ACCENT_WINDOW_FRACTION: f64 = 0.08;

/// A grouping is flagged ambiguous when a non-multiple runner-up scores at
/// least this fraction of the winner (e.g. 6/8 vs 3/4).
const AMBIGUITY_RATIO: f64 = 0.8;

/// Margin by which lag-4 must exceed lag-2 to win. Kept small because real
/// 4/4 backbeat mixes (kick-snare-kick-snare) correlate strongly at lag-2 and
/// only add a modest 4-beat increment from harmony/crashes; a large margin
/// turns most 4/4 songs into 2/4.
const COMPOSITE_4_MARGIN: f64 = 0.01;

/// Margin by which lag-6 must exceed its divisors (2 or 3) to win. Higher than
/// `COMPOSITE_4_MARGIN` because 2-bar phrasing in 3/4 waltzes commonly lifts
/// lag-6 slightly above lag-3, whereas true 6/8 has a clear secondary-accent
/// gap (or is detected directly via triplet subdivisions on g=2).
const COMPOSITE_6_MARGIN: f64 = 0.12;

/// Below this combined autocorrelation score there is no meaningful metrical
/// structure across the feature channels, so the estimate is reported as
/// "unknown" instead of guessing.
const CONFIDENCE_FLOOR: f64 = 0.3;

/// FFT size for beat-attack 3-band energy (~46ms at 44.1 kHz).
const ATTACK_FFT_SIZE: usize = 2048;

/// FFT size for beat-sustain 12-bin chroma (~93ms at 44.1 kHz, ~10.8 Hz/bin).
const CHROMA_FFT_SIZE: usize = 4096;

/// Minimum relative standard deviation (`std / mean`) in beat accents before
/// the onset-accent channel participates (prevents near-flat beat sequences
/// with sub-percent jitter from being amplified into fake periodicity).
const MIN_ACCENT_CV: f64 = 0.03;

/// Minimum mean-squared deviation in log-band energy before the 3-band channel
/// participates (prevents flat/identical clicks from amplifying float noise).
const MIN_BAND_VARIANCE: f64 = 5e-4;

/// Minimum mean-squared deviation in harmonic novelty before the chroma
/// channel participates (prevents unpitched percussion from injecting noise).
const MIN_HARM_VARIANCE: f64 = 4e-4;

/// An estimated time signature. Experimental — see module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct MeterEstimate {
    /// Estimated beats per bar (2, 3, 4, 5, 6, 7, or 12), or 0 when the
    /// metrical structure was too weak to group ("unknown").
    pub beats_per_bar: usize,
    /// Conventional notation for the estimate (e.g. "3/4", "4/4", "5/4",
    /// "6/8"), or "unknown" when `confidence` is below the reliability floor.
    /// The denominator is a convention, not a measured quantity.
    pub notation: String,
    /// Heuristic confidence in [0, 1]: the combined autocorrelation score of
    /// the winning grouping. Below ~0.3 the estimate is "unknown".
    pub confidence: f64,
    /// True when a non-multiple runner-up grouping scored nearly as well
    /// (>= 80%), most notably for 6/8 vs 3/4.
    pub ambiguous: bool,
}

/// Estimates the time signature from the beat grid implied by `bpm` and
/// `offset` over the given audio. Returns `None` when there's too little
/// data (few beats, or no measurable periodic structure at all).
///
/// `triplet_feel` should come from the BPM stage's subharmonic preference
/// pass (see `DetectionContext`): when the song has triplet subdivisions
/// (either from `triplet_feel` or measured directly from inter-beat onsets),
/// a winning 2-beat grouping is reported as 6/8 and a winning 4-beat grouping
/// as 12/8, since the beat unit is compound.
pub(crate) fn estimate_meter(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    bpm: f64,
    offset: f64,
    triplet_feel: bool,
) -> Option<MeterEstimate> {
    if bpm <= 0.0 || sample_rate == 0 {
        return None;
    }
    let interval = sample_rate as f64 * 60.0 / bpm;
    let first_beat = offset * sample_rate as f64;

    // Build the beat grid over the audio.
    let mut beats = Vec::new();
    let mut pos = first_beat;
    while pos >= interval {
        pos -= interval;
    }
    while pos < 0.0 {
        pos += interval;
    }
    let grid_limit = if !samples.is_empty() {
        samples.len()
    } else {
        onsets.iter().map(|o| o.pos).max().unwrap_or(0) + 1
    };
    while (pos as usize) < grid_limit {
        beats.push(pos as usize);
        pos += interval;
    }

    // Restrict the grid to the region actually covered by onsets so silent
    // intros/outros do not dilute phase statistics.
    if !onsets.is_empty() {
        let first_pos = onsets.iter().map(|o| o.pos).min().unwrap();
        let last_pos = onsets.iter().map(|o| o.pos).max().unwrap();
        beats.retain(|&b| b >= first_pos && b <= last_pos);
    }

    if beats.len() < MIN_BARS * GROUPINGS[0] {
        return None;
    }

    let valid_lags: Vec<usize> = GROUPINGS
        .iter()
        .copied()
        .filter(|&g| beats.len() >= MIN_BARS * g)
        .collect();
    if valid_lags.is_empty() {
        return None;
    }

    // Channel 1: onset accents (or waveform slopes when onset strengths are flat).
    let accents = beat_accents(onsets, samples, sample_rate, &beats, interval);
    let onset_scores = scalar_autocorr(&accents, &valid_lags, 1e-9, MIN_ACCENT_CV);

    // Channels 2 & 3: beat-synchronous 3-band attack energy and harmonic change.
    let (band_scores, harm_scores) = if !samples.is_empty() {
        spectral_and_harmonic_scores(samples, sample_rate, &beats, interval, &valid_lags)
    } else {
        (None, None)
    };

    let scores = combine_channels(&valid_lags, &[onset_scores, band_scores, harm_scores])?;

    let (g, winner_score) = select_winner(&scores)?;

    if winner_score < CONFIDENCE_FLOOR {
        return Some(MeterEstimate {
            beats_per_bar: 0,
            notation: "unknown".to_string(),
            confidence: winner_score.clamp(0.0, 1.0),
            ambiguous: false,
        });
    }

    // Ambiguity: a runner-up on a different grouping family (not a multiple of
    // the winner) that scored nearly as well.
    let ambiguous = scores
        .iter()
        .any(|&(sg, s)| sg != g && sg % g != 0 && s >= AMBIGUITY_RATIO * winner_score);

    let is_triplet = triplet_feel || has_triplet_subdivision(onsets, &beats, interval);
    let notation = if is_triplet && g == 2 {
        "6/8".to_string()
    } else if is_triplet && g == 4 {
        "12/8".to_string()
    } else {
        notation_for(g)
    };

    Some(MeterEstimate {
        beats_per_bar: g,
        notation,
        confidence: winner_score.clamp(0.0, 1.0),
        ambiguous,
    })
}

/// Mean-centered Pearson autocorrelation of a 1D beat sequence at `lags`.
/// Normalizing by the overlapping window energies keeps all lags on equal
/// footing regardless of beat count. Returns `None` if absolute variance is at
/// or below `min_variance`, or if relative spread `std / |mean|` is below
/// `min_cv`.
fn scalar_autocorr(
    values: &[f64],
    lags: &[usize],
    min_variance: f64,
    min_cv: f64,
) -> Option<Vec<f64>> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = values.iter().map(|&v| v - mean).collect();
    let energy: f64 = centered.iter().map(|&x| x * x).sum();
    let variance = energy / n as f64;
    if variance <= min_variance {
        return None;
    }
    if min_cv > 0.0 && mean.abs() > 1e-9 && variance.sqrt() / mean.abs() < min_cv {
        return None;
    }

    Some(
        lags.iter()
            .map(|&g| {
                let mut num = 0.0;
                let mut ea = 0.0;
                let mut eb = 0.0;
                for k in 0..n - g {
                    let a = centered[k];
                    let b = centered[k + g];
                    num += a * b;
                    ea += a * a;
                    eb += b * b;
                }
                let denom = (ea * eb).sqrt();
                if denom > 1e-12 {
                    num / denom
                } else {
                    0.0
                }
            })
            .collect(),
    )
}

/// Computes beat-synchronous 3-band attack energy and 12-bin chroma harmonic
/// novelty, returning each channel's normalized autocorrelation curve over
/// `lags` (or `None` when a channel has insufficient variance).
fn spectral_and_harmonic_scores(
    samples: &[f32],
    sample_rate: u32,
    beats: &[usize],
    interval: f64,
    lags: &[usize],
) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
    let n_beats = beats.len();
    let mut planner = FftPlanner::<f64>::new();

    // --- 3-band attack energy ---
    let attack_fft = planner.plan_fft_forward(ATTACK_FFT_SIZE);
    let attack_win = hann_window(ATTACK_FFT_SIZE);
    let mut attack_buf = vec![Complex64::new(0.0, 0.0); ATTACK_FFT_SIZE];
    let attack_bin_hz = sample_rate as f64 / ATTACK_FFT_SIZE as f64;
    let attack_bins = ATTACK_FFT_SIZE / 2 + 1;

    let mut raw_bands = vec![[0.0f64; 3]; n_beats];
    for (idx, &b) in beats.iter().enumerate() {
        // Center the Hann window on the beat so small onset jitter sits at
        // the flat peak of the window (derivative ~ 0) rather than a steep edge.
        let start = b.saturating_sub(ATTACK_FFT_SIZE / 2);
        fill_windowed_frame(samples, start, &attack_win, &mut attack_buf);
        attack_fft.process(&mut attack_buf);

        let mut power = [0.0f64; 3];
        for (k, bin) in attack_buf.iter().enumerate().take(attack_bins).skip(1) {
            let hz = k as f64 * attack_bin_hz;
            let p = bin.norm_sqr();
            if (30.0..160.0).contains(&hz) {
                power[0] += p;
            } else if (160.0..2000.0).contains(&hz) {
                power[1] += p;
            } else if (2000.0..10000.0).contains(&hz) {
                power[2] += p;
            }
        }
        let norm = ATTACK_FFT_SIZE as f64;
        raw_bands[idx] = [
            power[0].sqrt() / norm,
            power[1].sqrt() / norm,
            power[2].sqrt() / norm,
        ];
    }

    // Gain-invariant log compression of the 3 bands.
    let mean_total: f64 =
        raw_bands.iter().map(|b| b[0] + b[1] + b[2]).sum::<f64>() / n_beats as f64;
    let band_scores = if mean_total > 1e-9 {
        let mut log_bands = vec![[0.0f64; 3]; n_beats];
        let mut means = [0.0f64; 3];
        for (idx, b) in raw_bands.iter().enumerate() {
            for c in 0..3 {
                let v = (1.0 + 10.0 * b[c] / mean_total).ln();
                log_bands[idx][c] = v;
                means[c] += v;
            }
        }
        for m in &mut means {
            *m /= n_beats as f64;
        }
        let mut total_energy = 0.0;
        for row in &mut log_bands {
            for c in 0..3 {
                row[c] -= means[c];
                total_energy += row[c] * row[c];
            }
        }
        if total_energy / n_beats as f64 > MIN_BAND_VARIANCE {
            Some(
                lags.iter()
                    .map(|&g| {
                        let mut num = 0.0;
                        let mut ea = 0.0;
                        let mut eb = 0.0;
                        for k in 0..n_beats - g {
                            for (&a, &b) in log_bands[k].iter().zip(&log_bands[k + g]) {
                                num += a * b;
                                ea += a * a;
                                eb += b * b;
                            }
                        }
                        let denom = (ea * eb).sqrt();
                        if denom > 1e-12 {
                            num / denom
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };

    // --- 12-bin chroma harmonic novelty ---
    let chroma_fft = planner.plan_fft_forward(CHROMA_FFT_SIZE);
    let chroma_win = hann_window(CHROMA_FFT_SIZE);
    let mut chroma_buf = vec![Complex64::new(0.0, 0.0); CHROMA_FFT_SIZE];
    let chroma_bin_hz = sample_rate as f64 / CHROMA_FFT_SIZE as f64;
    let chroma_bins = CHROMA_FFT_SIZE / 2 + 1;

    // Precompute FFT bin -> pitch class [0..12) for musical range [65 Hz, 4000 Hz].
    let bin_to_pc: Vec<Option<usize>> = (0..chroma_bins)
        .map(|k| {
            let hz = k as f64 * chroma_bin_hz;
            if !(65.0..=4000.0).contains(&hz) {
                return None;
            }
            let midi = 69.0 + 12.0 * (hz / 440.0).log2();
            Some((midi.round() as i32).rem_euclid(12) as usize)
        })
        .collect();

    let sustain_shift = if interval > CHROMA_FFT_SIZE as f64 {
        (interval * 0.15) as usize
    } else {
        0
    };

    let mut chromas = vec![[0.0f64; 12]; n_beats];
    let mut chroma_valid = vec![false; n_beats];
    for (idx, &b) in beats.iter().enumerate() {
        let start = b + sustain_shift;
        fill_windowed_frame(samples, start, &chroma_win, &mut chroma_buf);
        chroma_fft.process(&mut chroma_buf);

        let mut vec12 = [0.0f64; 12];
        for (k, bin) in chroma_buf.iter().enumerate().take(chroma_bins).skip(1) {
            if let Some(pc) = bin_to_pc[k] {
                vec12[pc] += bin.norm_sqr();
            }
        }
        let norm = vec12.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for v in &mut vec12 {
                *v /= norm;
            }
            chromas[idx] = vec12;
            chroma_valid[idx] = true;
        }
    }

    // Beat-to-beat cosine distance: spikes on chord changes (typically beat 1),
    // independent of whether the same chord repeats every bar.
    let mut novelty = vec![0.0f64; n_beats];
    let mut sum_nov = 0.0;
    let mut count_nov = 0usize;
    for k in 1..n_beats {
        if chroma_valid[k] && chroma_valid[k - 1] {
            let dot: f64 = (0..12).map(|i| chromas[k][i] * chromas[k - 1][i]).sum();
            let dist = (1.0 - dot).clamp(0.0, 1.0);
            novelty[k] = dist;
            sum_nov += dist;
            count_nov += 1;
        }
    }
    if count_nov > 0 {
        novelty[0] = sum_nov / count_nov as f64;
    }

    let harm_scores = scalar_autocorr(&novelty, lags, MIN_HARM_VARIANCE, 0.0);
    (band_scores, harm_scores)
}

/// Combines active autocorrelation channels using peak-weighted averaging so
/// an informative channel (e.g. harmonic change on flat-loudness piano) is not
/// drowned out by a flat channel, while pure noise stays near zero.
fn combine_channels(lags: &[usize], channels: &[Option<Vec<f64>>]) -> Option<Vec<(usize, f64)>> {
    let mut weighted = vec![0.0f64; lags.len()];
    let mut total_weight = 0.0;

    for ch in channels.iter().flatten() {
        let peak = ch.iter().copied().fold(0.0f64, f64::max);
        let weight = 0.1 + peak;
        for (dst, &val) in weighted.iter_mut().zip(ch.iter()) {
            *dst += weight * val;
        }
        total_weight += weight;
    }

    if total_weight <= 0.0 {
        return None;
    }

    Some(
        lags.iter()
            .zip(weighted.iter())
            .map(|(&g, &s)| (g, s / total_weight))
            .collect(),
    )
}

/// Picks the winning grouping via divisor-corrected selection: starts at the
/// highest-scoring lag, then demotes to a proper divisor whenever the larger
/// lag does not beat that divisor by at least the required composite margin.
fn select_winner(scores: &[(usize, f64)]) -> Option<(usize, f64)> {
    let &(mut best_g, mut best_score) = scores
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))?;

    if best_score <= 0.0 {
        return None;
    }

    loop {
        let margin = if best_g == 4 {
            COMPOSITE_4_MARGIN
        } else {
            COMPOSITE_6_MARGIN
        };
        let divisor = scores
            .iter()
            .filter(|&&(d, s)| d < best_g && best_g.is_multiple_of(d) && s >= best_score - margin)
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        match divisor {
            Some(&(d, s)) => {
                best_g = d;
                best_score = s;
            }
            None => return Some((best_g, best_score)),
        }
    }
}

/// Checks whether inter-beat onsets cluster strongly at 1/3 and 2/3 of the
/// beat interval rather than 1/2, indicating compound (triplet) subdivision
/// even when the BPM stage did not trigger a /3 subharmonic flip.
fn has_triplet_subdivision(onsets: &[Onset], beats: &[usize], interval: f64) -> bool {
    if onsets.is_empty() || beats.len() < 4 || interval <= 0.0 {
        return false;
    }
    let first_beat = beats[0] as f64;
    let last_beat = *beats.last().unwrap() as f64;

    let mut interior_count = 0usize;
    let mut duple_weight = 0.0;
    let mut triplet_weight = 0.0;

    for o in onsets {
        let pos = o.pos as f64;
        if pos < first_beat || pos > last_beat {
            continue;
        }
        let phase = ((pos - first_beat) / interval).rem_euclid(1.0);
        if !(0.12..=0.88).contains(&phase) {
            continue;
        }
        interior_count += 1;
        if (phase - 0.5).abs() <= 0.08 {
            duple_weight += o.strength;
        } else if (phase - 1.0 / 3.0).abs() <= 0.075 || (phase - 2.0 / 3.0).abs() <= 0.075 {
            triplet_weight += o.strength;
        }
    }

    if interior_count < beats.len() / 2 || triplet_weight <= 0.0 {
        return false;
    }
    // Compare density (weight per unit phase width): duple width = 0.16,
    // triplet width = 0.30.
    let triplet_density = triplet_weight / 0.30;
    let duple_density = duple_weight / 0.16;
    triplet_density > 2.0 * duple_density
}

fn hann_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect()
}

fn fill_windowed_frame(samples: &[f32], start: usize, window: &[f64], buf: &mut [Complex64]) {
    let n = window.len();
    for i in 0..n {
        let s = samples.get(start + i).copied().unwrap_or(0.0) as f64;
        buf[i] = Complex64::new(s * window[i], 0.0);
    }
}

/// Computes an accent score per beat: summed onset strengths within
/// +/- ACCENT_WINDOW_FRACTION of the beat interval around each beat
/// position. If onset strengths carry no information (all equal, e.g.
/// hand-built onset lists), falls back to waveform leading-edge energy at
/// the beat positions.
fn beat_accents(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    beats: &[usize],
    interval: f64,
) -> Vec<f64> {
    let strengths_uniform = onsets
        .iter()
        .map(|o| o.strength)
        .fold(None::<(f64, f64)>, |acc, s| {
            Some(match acc {
                None => (s, s),
                Some((lo, hi)) => (lo.min(s), hi.max(s)),
            })
        })
        .is_none_or(|(lo, hi)| hi - lo < 0.05);

    if strengths_uniform && !samples.is_empty() {
        let slopes = compute_slopes(samples, sample_rate);
        return beats
            .iter()
            .map(|&b| if b < slopes.len() { slopes[b] } else { 0.0 })
            .collect();
    }

    let window = interval * ACCENT_WINDOW_FRACTION;
    beats
        .iter()
        .map(|&b| {
            onsets
                .iter()
                .filter(|o| (o.pos as f64 - b as f64).abs() <= window)
                .map(|o| o.strength)
                .sum()
        })
        .collect()
}

fn notation_for(beats_per_bar: usize) -> String {
    match beats_per_bar {
        2 => "2/4",
        3 => "3/4",
        4 => "4/4",
        6 => "6/8",
        _ => "unknown",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 44100;

    /// Deterministic pseudo-noise in [-0.5, 0.5), used to simulate the
    /// accent variability of real performances/recordings.
    fn noise(k: usize) -> f64 {
        (k as f64 * 0.618_033_988_749_894_9).fract() - 0.5
    }

    /// Builds an onset train at exactly `bpm` with strengths following
    /// `pattern` cyclically (e.g. [2,1,1] = waltz), plus matching audio for
    /// the fallback path. `noise_amp` adds `noise_amp * noise(k)` to each
    /// strength (0.0 = clean pattern).
    fn accent_train(
        bpm: f64,
        num_beats: usize,
        pattern: &[f64],
        noise_amp: f64,
    ) -> (Vec<Onset>, Vec<f32>, f64, f64) {
        let interval_f = SR as f64 * 60.0 / bpm;
        let offset = 0.1; // seconds
        let num_frames = (offset * SR as f64 + num_beats as f64 * interval_f + interval_f) as usize;
        let mut samples = vec![0.0f32; num_frames];
        let mut onsets = Vec::new();

        for k in 0..num_beats {
            let jitter = (k % 7) as i64 - 3;
            let pos = (offset * SR as f64 + k as f64 * interval_f).round() as i64 + jitter;
            let pos = pos.max(0) as usize;
            let strength = (pattern[k % pattern.len()] + noise_amp * noise(k)).max(0.05);
            onsets.push(Onset::new(pos, strength));
            // Short decaying click scaled by the accent, for the fallback path.
            let click_len = 300;
            for i in 0..click_len {
                if pos + i < num_frames {
                    samples[pos + i] =
                        (strength as f32) * (1.0 - i as f32 / click_len as f32).max(0.0);
                }
            }
        }

        (onsets, samples, bpm, offset)
    }

    /// Synthesizes a decaying sine burst (for kick/snare/crash band tests).
    fn add_burst(samples: &mut [f32], pos: usize, freq_hz: f64, len: usize, amp: f32) {
        for i in 0..len {
            if pos + i < samples.len() {
                let env = (-(i as f64) / (len as f64 * 0.25)).exp() as f32;
                let phase = std::f64::consts::TAU * freq_hz * i as f64 / SR as f64;
                samples[pos + i] += amp * env * phase.sin() as f32;
            }
        }
    }

    /// Synthesizes a sustained triad chord over `[pos, pos + len)` with equal
    /// loudness per beat (tests harmonic-change meter detection).
    fn add_chord(samples: &mut [f32], pos: usize, freqs: &[f64], len: usize, amp: f32) {
        let per_voice = amp / freqs.len() as f32;
        for i in 0..len {
            if pos + i < samples.len() {
                let t = i as f64 / SR as f64;
                let mut sum = 0.0f32;
                for &f in freqs {
                    sum += (std::f64::consts::TAU * f * t).sin() as f32;
                }
                samples[pos + i] += per_voice * sum;
            }
        }
    }

    #[test]
    fn four_four_accent_pattern_reports_four_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0, 1.5, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
        assert!(est.confidence > 0.3, "confidence {}", est.confidence);
        assert!(!est.ambiguous);
    }

    #[test]
    fn three_four_accent_pattern_reports_three_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "3/4");
        assert!(est.confidence > 0.3, "confidence {}", est.confidence);
    }

    #[test]
    fn two_four_accent_pattern_reports_two_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "2/4");
    }

    #[test]
    fn six_eight_accent_pattern_reports_six_eight() {
        let (onsets, samples, bpm, offset) =
            accent_train(120.0, 48, &[2.0, 1.0, 1.0, 1.4, 1.0, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "6/8");
        assert!(!est.ambiguous);
    }

    #[test]
    fn uniform_accents_report_low_confidence() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false);
        match est {
            None => {}
            Some(est) => assert!(
                est.confidence < 0.3,
                "uniform accents should not produce a confident estimate, got {}",
                est.confidence
            ),
        }
    }

    #[test]
    fn too_few_beats_returns_none() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 4, &[2.0, 1.0], 0.0);
        assert!(estimate_meter(&onsets, &samples, SR, bpm, offset, false).is_none());
    }

    #[test]
    fn noisy_four_four_still_reports_four_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0, 1.5, 1.0], 1.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
    }

    #[test]
    fn noisy_waltz_still_reports_three_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0, 1.0], 1.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "3/4");
    }

    #[test]
    fn noisy_six_eight_still_reports_six_eight() {
        let (onsets, samples, bpm, offset) =
            accent_train(120.0, 48, &[2.0, 1.0, 1.0, 1.4, 1.0, 1.0], 0.6);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "6/8");
    }

    #[test]
    fn pure_noise_reports_low_confidence() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[1.0], 1.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false);
        match est {
            None => {}
            Some(est) => assert!(
                est.confidence < 0.3,
                "pure noise should not produce a confident estimate, got {}",
                est.confidence
            ),
        }
    }

    #[test]
    fn weak_accent_structure_reports_unknown() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[1.1, 1.0, 1.05, 1.0], 0.6);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "unknown");
        assert_eq!(est.beats_per_bar, 0);
        assert!(est.confidence < 0.3);
    }

    // --- Spectral & harmonic channel tests ---------------------------------

    #[test]
    fn flat_loudness_harmonic_waltz_reports_three_four() {
        // Equal-loudness onsets and equal-amplitude chords changing every 3
        // beats (C -> F -> G -> Am): scalar onset accent is completely flat,
        // so only beat-synchronous chroma novelty can hear the 3/4 barline.
        let bpm = 120.0;
        let interval = SR as f64 * 60.0 / bpm;
        let offset = 0.1;
        let num_beats = 48;
        let num_frames = (offset * SR as f64 + (num_beats + 2) as f64 * interval) as usize;
        let mut samples = vec![0.0f32; num_frames];
        let mut onsets = Vec::new();

        let chords: [&[f64]; 4] = [
            &[261.63, 329.63, 392.00], // C major
            &[349.23, 440.00, 523.25], // F major
            &[392.00, 493.88, 587.33], // G major
            &[220.00, 261.63, 329.63], // A minor
        ];

        for k in 0..num_beats {
            let pos = (offset * SR as f64 + k as f64 * interval).round() as usize;
            onsets.push(Onset::new(pos, 1.0));
            let chord = chords[(k / 3) % chords.len()];
            add_chord(&mut samples, pos, chord, interval as usize, 0.5);
        }

        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "3/4");
        assert!(est.confidence > 0.3, "confidence {}", est.confidence);
    }

    #[test]
    fn flat_loudness_rock_drums_and_chords_reports_four_four() {
        // Brickwalled 4/4 pop/rock: equal onset strengths on every beat,
        // kick (80 Hz) on 1 & 3, snare (600 Hz) on 2 & 4, and chord changes
        // every 4 beats. Old scalar onset autocorrelation returned "unknown";
        // band energy alone looks like 2/4; combined with chroma it resolves
        // cleanly to 4/4.
        let bpm = 120.0;
        let interval = SR as f64 * 60.0 / bpm;
        let offset = 0.1;
        let num_beats = 64;
        let num_frames = (offset * SR as f64 + (num_beats + 2) as f64 * interval) as usize;
        let mut samples = vec![0.0f32; num_frames];
        let mut onsets = Vec::new();

        let chords: [&[f64]; 4] = [
            &[261.63, 329.63, 392.00], // C
            &[392.00, 493.88, 587.33], // G
            &[220.00, 261.63, 329.63], // Am
            &[349.23, 440.00, 523.25], // F
        ];

        for k in 0..num_beats {
            let pos = (offset * SR as f64 + k as f64 * interval).round() as usize;
            onsets.push(Onset::new(pos, 1.0));
            if k % 2 == 0 {
                add_burst(&mut samples, pos, 80.0, 2000, 0.5); // kick
            } else {
                add_burst(&mut samples, pos, 600.0, 2000, 0.5); // snare
            }
            let chord = chords[(k / 4) % chords.len()];
            add_chord(&mut samples, pos, chord, interval as usize, 0.3);
        }

        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
        assert!(est.confidence > 0.3, "confidence {}", est.confidence);
    }

    #[test]
    fn four_four_with_three_bar_phrase_accent_stays_four_four() {
        // Regression test for the lag-12 harmonic-leakage bug: a 4/4 pattern
        // where every 3rd bar has a mild extra phrase accent should still
        // report 4/4, not 12/8.
        let pattern = [
            2.2, 1.0, 1.5, 1.0, // bar 1 (phrase start)
            1.9, 1.0, 1.5, 1.0, // bar 2
            1.9, 1.0, 1.5, 1.0, // bar 3
        ];
        let (onsets, samples, bpm, offset) = accent_train(120.0, 72, &pattern, 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
    }

    // --- Triplet-aware notation refinement ---------------------------------

    #[test]
    fn triplet_feel_maps_four_beats_to_twelve_eight() {
        let (onsets, samples, bpm, offset) = accent_train(68.0, 48, &[2.0, 1.0, 1.5, 1.0], 0.0);
        let est =
            estimate_meter(&onsets, &samples, SR, bpm, offset, true).expect("expected an estimate");
        assert_eq!(est.notation, "12/8");
        assert_eq!(est.beats_per_bar, 4);
    }

    #[test]
    fn triplet_feel_maps_two_beats_to_six_eight() {
        let (onsets, samples, bpm, offset) = accent_train(68.0, 48, &[2.0, 1.0], 0.0);
        let est =
            estimate_meter(&onsets, &samples, SR, bpm, offset, true).expect("expected an estimate");
        assert_eq!(est.notation, "6/8");
        assert_eq!(est.beats_per_bar, 2);
    }

    #[test]
    fn direct_triplet_subdivisions_map_two_beats_to_six_eight_without_bpm_flag() {
        // Even when triplet_feel is false (BPM did not flip /3), inter-beat
        // onsets landing on 1/3 and 2/3 of each beat identify 6/8.
        let bpm = 80.0;
        let interval = SR as f64 * 60.0 / bpm;
        let offset = 0.1;
        let num_beats = 48;
        let num_frames = (offset * SR as f64 + (num_beats + 2) as f64 * interval) as usize;
        let samples = vec![0.0f32; num_frames];
        let mut onsets = Vec::new();

        for k in 0..num_beats {
            let base = offset * SR as f64 + k as f64 * interval;
            let beat_strength = if k % 2 == 0 { 2.0 } else { 1.2 };
            onsets.push(Onset::new(base.round() as usize, beat_strength));
            onsets.push(Onset::new((base + interval / 3.0).round() as usize, 0.7));
            onsets.push(Onset::new(
                (base + 2.0 * interval / 3.0).round() as usize,
                0.7,
            ));
        }

        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "6/8");
        assert_eq!(est.beats_per_bar, 2);
    }

    #[test]
    fn no_triplet_feel_keeps_simple_notation() {
        let (onsets, samples, bpm, offset) = accent_train(68.0, 48, &[2.0, 1.0, 1.5, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
    }
}
