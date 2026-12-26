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

use crate::meter_model::predict_meter_probs;
use crate::offset::compute_slopes;
use crate::Onset;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

/// Length of the beat-synchronous feature vector consumed by the meter model.
pub const METER_FEATURE_DIM: usize = 96;

/// Autocorrelation lags computed per feature channel (1..=12 beats).
const FEATURE_LAGS: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

/// Minimum number of beats required before estimating meter.
const MIN_BEATS: usize = 8;

/// Fraction of the beat interval on either side of a beat position within
/// which onsets count toward that beat's accent.
const ACCENT_WINDOW_FRACTION: f64 = 0.08;

/// Minimum softmax probability required to commit to a time signature; below
/// this threshold the estimate is reported as "unknown".
const CONFIDENCE_FLOOR: f64 = 0.65;

/// Minimum peak autocorrelation across active channels required before running
/// the classifier (prevents pure noise or uniform clicks from receiving a
/// confident class prior).
const MIN_CHANNEL_PEAK: f32 = 0.25;

/// Runner-up probability ratio above which a committed estimate is flagged
/// ambiguous.
const AMBIGUITY_RATIO: f64 = 0.45;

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
    let feat = extract_meter_features(onsets, samples, sample_rate, bpm, offset, triplet_feel)?;

    // Reject flat/unstructured signals (pure noise, identical clicks) before
    // running the classifier so class priors cannot invent a meter.
    let any_active = feat[75] > 0.5 || feat[76] > 0.5 || feat[77] > 0.5;
    let max_bar_peak = [1usize, 2, 3, 5]
        .into_iter()
        .map(|lag| (0..5).map(|ch| feat[ch * 12 + lag]).fold(0.0f32, f32::max))
        .fold(0.0f32, f32::max);
    if !any_active || max_bar_peak < MIN_CHANNEL_PEAK {
        return Some(MeterEstimate {
            beats_per_bar: 0,
            notation: "unknown".to_string(),
            confidence: (max_bar_peak as f64).clamp(0.0, 1.0),
            ambiguous: false,
        });
    }

    let probs = predict_meter_probs(&feat);
    let mut order = [(0usize, probs[0]), (1, probs[1]), (2, probs[2])];
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (best_cls, best_prob) = (order[0].0, order[0].1 as f64);
    let runner_up = order[1].1 as f64;

    if best_prob < CONFIDENCE_FLOOR {
        return Some(MeterEstimate {
            beats_per_bar: 0,
            notation: "unknown".to_string(),
            confidence: best_prob.clamp(0.0, 1.0),
            ambiguous: false,
        });
    }

    let ambiguous = runner_up >= AMBIGUITY_RATIO * best_prob;

    // Promote duple predictions with clear triplet subdivisions to 6/8 or
    // 12/8, and 3-beat predictions with a strong 6-beat secondary-accent gap
    // (e.g. [2, 1, 1, 1.4, 1, 1]) to 6/8.
    let lag2 = active_lag_mean(&feat, 1); // lag 2
    let lag4 = active_lag_mean(&feat, 3); // lag 4
    let max_lag3 = (0..5).map(|ch| feat[ch * 12 + 2]).fold(0.0f32, f32::max);
    let max_lag6 = (0..5).map(|ch| feat[ch * 12 + 5]).fold(0.0f32, f32::max);
    let has_triplet_subdiv = triplet_feel || feat[73] > 0.20;

    let (beats_per_bar, notation) = match best_cls {
        0 if has_triplet_subdiv => {
            if lag4 > lag2 + 0.02 {
                (4, "12/8".to_string())
            } else {
                (2, "6/8".to_string())
            }
        }
        0 => (4, "4/4".to_string()),
        1 if feat[75] > 0.5 && feat[5] - feat[2] > 0.10 => (6, "6/8".to_string()),
        1 => (3, "3/4".to_string()),
        _ if !has_triplet_subdiv
            && feat[73] <= 0.0
            && max_lag3 >= 0.5
            && max_lag3 >= max_lag6 - 0.10 =>
        {
            (3, "3/4".to_string())
        }
        _ => {
            if lag4 > lag2 + 0.02 {
                (4, "12/8".to_string())
            } else if has_triplet_subdiv {
                (2, "6/8".to_string())
            } else {
                (6, "6/8".to_string())
            }
        }
    };

    Some(MeterEstimate {
        beats_per_bar,
        notation,
        confidence: best_prob.clamp(0.0, 1.0),
        ambiguous,
    })
}

fn active_lag_mean(feat: &[f32; METER_FEATURE_DIM], lag_idx: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    let actives = [
        feat[75] > 0.5,
        feat[76] > 0.5,
        feat[76] > 0.5,
        feat[76] > 0.5,
        feat[77] > 0.5,
    ];
    for (ch, &active) in actives.iter().enumerate() {
        if active {
            sum += feat[ch * 12 + lag_idx];
            n += 1;
        }
    }
    if n > 0 {
        sum / n as f32
    } else {
        0.0
    }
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

/// Extracts an 84-dimensional beat-synchronous feature vector for meter
/// classification:
/// - `[0..60]`: lags `1..=12` Pearson autocorrelation for 5 channels
///   (onset accent, low/mid/high attack bands, chroma harmonic novelty).
/// - `[60..72]`: 12-bin sub-beat onset phase histogram (`lcm(2,3,4) = 12`).
/// - `[72..84]`: 12 summary scalars (triplet flag, triplet/duple log-ratio,
///   normalized log BPM, 3 channel-active flags, 5 channel lag 2..=6 peaks,
///   and mean lag-3 minus lag-4 contrast).
///
/// Returns `None` when fewer than 8 beats are available.
pub fn extract_meter_features(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    bpm: f64,
    offset: f64,
    triplet_feel: bool,
) -> Option<[f32; METER_FEATURE_DIM]> {
    if bpm <= 0.0 || sample_rate == 0 {
        return None;
    }
    let interval = sample_rate as f64 * 60.0 / bpm;
    let first_beat = offset * sample_rate as f64;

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
    if !onsets.is_empty() {
        let first_pos = onsets.iter().map(|o| o.pos).min().unwrap();
        let last_pos = onsets.iter().map(|o| o.pos).max().unwrap();
        beats.retain(|&b| b >= first_pos && b <= last_pos);
    }
    if beats.len() < MIN_BEATS {
        return None;
    }

    let mut feat = [0.0f32; METER_FEATURE_DIM];

    // 1. Onset accent autocorrelation (lags 1..=12).
    let accents = beat_accents(onsets, samples, sample_rate, &beats, interval);
    let accent_ac = scalar_autocorr_12(&accents, 1e-9, MIN_ACCENT_CV);
    if let Some(ac) = &accent_ac {
        for (i, &v) in ac.iter().enumerate() {
            feat[i] = v as f32;
        }
    }

    // 2..5. Per-band (low, mid, high) attack energy + chroma harmonic novelty.
    let (low_ac, mid_ac, high_ac, harm_ac) = if !samples.is_empty() {
        spectral_and_harmonic_autocorrs_12(samples, sample_rate, &beats, interval)
    } else {
        (None, None, None, None)
    };
    for (ch_idx, opt) in [&low_ac, &mid_ac, &high_ac, &harm_ac].iter().enumerate() {
        if let Some(ac) = opt {
            let base = (ch_idx + 1) * 12;
            for (i, &v) in ac.iter().enumerate() {
                feat[base + i] = v as f32;
            }
        }
    }

    // 6. 12-bin sub-beat onset phase histogram ([60..72]).
    let (phase_hist, triplet_log_ratio) = subbeat_phase_histogram(onsets, &beats, interval);
    for (i, &v) in phase_hist.iter().enumerate() {
        feat[60 + i] = v as f32;
    }

    // 7. 12 summary scalars ([72..84]).
    let accent_active = accent_ac.is_some();
    let band_active = low_ac.is_some() || mid_ac.is_some() || high_ac.is_some();
    let harm_active = harm_ac.is_some();
    let peak_2_6 = |opt: &Option<[f64; 12]>| -> f32 {
        opt.map_or(0.0, |ac| {
            ac[1..6].iter().copied().fold(0.0f64, f64::max) as f32
        })
    };

    let mut contrast_sum = 0.0f64;
    let mut contrast_n = 0usize;
    for ac in [&accent_ac, &low_ac, &mid_ac, &high_ac, &harm_ac]
        .into_iter()
        .flatten()
    {
        contrast_sum += ac[2] - ac[3]; // lag 3 minus lag 4
        contrast_n += 1;
    }

    feat[72] = if triplet_feel { 1.0 } else { 0.0 };
    feat[73] = triplet_log_ratio as f32;
    feat[74] = ((bpm / 120.0).ln().clamp(-2.0, 2.0) / 2.0) as f32;
    feat[75] = if accent_active { 1.0 } else { 0.0 };
    feat[76] = if band_active { 1.0 } else { 0.0 };
    feat[77] = if harm_active { 1.0 } else { 0.0 };
    feat[78] = peak_2_6(&accent_ac);
    feat[79] = peak_2_6(&low_ac);
    feat[80] = peak_2_6(&mid_ac);
    feat[81] = peak_2_6(&high_ac);
    feat[82] = peak_2_6(&harm_ac);
    feat[83] = if contrast_n > 0 {
        (contrast_sum / contrast_n as f64) as f32
    } else {
        0.0
    };

    // 8. 12-bin sub-beat audio attack-energy profile ([84..96]).
    if !samples.is_empty() {
        let profile = subbeat_attack_profile(samples, &beats, interval);
        for (i, &v) in profile.iter().enumerate() {
            feat[84 + i] = v as f32;
        }
    }

    Some(feat)
}

/// Measures average positive RMS energy flux across 12 evenly spaced phases
/// inside each beat (`lcm(2, 3, 4) = 12`). Captures soft triplet strumming,
/// hi-hats, and piano arpeggios that discrete onset peak-picking can miss.
fn subbeat_attack_profile(samples: &[f32], beats: &[usize], interval: f64) -> [f64; 12] {
    let mut bin_rms = [0.0f64; 12];
    let step = interval / 12.0;
    if step < 4.0 || beats.len() < 4 {
        return bin_rms;
    }
    let step_len = (step as usize).max(1);
    let mut count = 0usize;
    for &b in beats {
        let end_beat = b + interval as usize;
        if end_beat > samples.len() {
            break;
        }
        for (k, slot) in bin_rms.iter_mut().enumerate() {
            let s0 = b + (k as f64 * step) as usize;
            let s1 = (s0 + step_len).min(samples.len());
            if s1 > s0 {
                let sq: f64 = samples[s0..s1]
                    .iter()
                    .map(|&v| {
                        let vf = v as f64;
                        vf * vf
                    })
                    .sum();
                *slot += (sq / (s1 - s0) as f64).sqrt();
            }
        }
        count += 1;
    }
    if count == 0 {
        return [0.0; 12];
    }
    for v in &mut bin_rms {
        *v /= count as f64;
    }
    // Positive circular energy flux (attack into each 1/12th phase bin).
    let mut flux = [0.0f64; 12];
    let mut sum_flux = 0.0;
    for k in 0..12 {
        let prev = bin_rms[(k + 11) % 12];
        let d = (bin_rms[k] - prev).max(0.0);
        flux[k] = d;
        sum_flux += d;
    }
    if sum_flux > 1e-9 {
        for v in &mut flux {
            *v /= sum_flux;
        }
    }
    flux
}

fn scalar_autocorr_12(values: &[f64], min_variance: f64, min_cv: f64) -> Option<[f64; 12]> {
    let n = values.len();
    if n < 8 {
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

    let mut out = [0.0f64; 12];
    for (idx, &g) in FEATURE_LAGS.iter().enumerate() {
        if n <= g + 2 {
            continue;
        }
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
            out[idx] = num / denom;
        }
    }
    Some(out)
}

#[allow(clippy::type_complexity)]
fn spectral_and_harmonic_autocorrs_12(
    samples: &[f32],
    sample_rate: u32,
    beats: &[usize],
    interval: f64,
) -> (
    Option<[f64; 12]>,
    Option<[f64; 12]>,
    Option<[f64; 12]>,
    Option<[f64; 12]>,
) {
    let n_beats = beats.len();
    let mut planner = FftPlanner::<f64>::new();

    let attack_fft = planner.plan_fft_forward(ATTACK_FFT_SIZE);
    let attack_win = hann_window(ATTACK_FFT_SIZE);
    let mut attack_buf = vec![Complex64::new(0.0, 0.0); ATTACK_FFT_SIZE];
    let attack_bin_hz = sample_rate as f64 / ATTACK_FFT_SIZE as f64;
    let attack_bins = ATTACK_FFT_SIZE / 2 + 1;

    let mut raw_bands = vec![[0.0f64; 3]; n_beats];
    for (idx, &b) in beats.iter().enumerate() {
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

    let mean_total: f64 =
        raw_bands.iter().map(|b| b[0] + b[1] + b[2]).sum::<f64>() / n_beats as f64;
    let (low_ac, mid_ac, high_ac) = if mean_total > 1e-9 {
        let mut low = Vec::with_capacity(n_beats);
        let mut mid = Vec::with_capacity(n_beats);
        let mut high = Vec::with_capacity(n_beats);
        for b in &raw_bands {
            low.push((1.0 + 10.0 * b[0] / mean_total).ln());
            mid.push((1.0 + 10.0 * b[1] / mean_total).ln());
            high.push((1.0 + 10.0 * b[2] / mean_total).ln());
        }
        (
            scalar_autocorr_12(&low, MIN_BAND_VARIANCE * 0.25, 0.0),
            scalar_autocorr_12(&mid, MIN_BAND_VARIANCE * 0.25, 0.0),
            scalar_autocorr_12(&high, MIN_BAND_VARIANCE * 0.25, 0.0),
        )
    } else {
        (None, None, None)
    };

    let chroma_fft = planner.plan_fft_forward(CHROMA_FFT_SIZE);
    let chroma_win = hann_window(CHROMA_FFT_SIZE);
    let mut chroma_buf = vec![Complex64::new(0.0, 0.0); CHROMA_FFT_SIZE];
    let chroma_bin_hz = sample_rate as f64 / CHROMA_FFT_SIZE as f64;
    let chroma_bins = CHROMA_FFT_SIZE / 2 + 1;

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

    let harm_ac = scalar_autocorr_12(&novelty, MIN_HARM_VARIANCE, 0.0);
    (low_ac, mid_ac, high_ac, harm_ac)
}

fn subbeat_phase_histogram(onsets: &[Onset], beats: &[usize], interval: f64) -> ([f64; 12], f64) {
    let mut hist = [0.0f64; 12];
    if onsets.is_empty() || beats.len() < 4 || interval <= 0.0 {
        return (hist, 0.0);
    }
    let first_beat = beats[0] as f64;
    let last_beat = *beats.last().unwrap() as f64;
    let mut total = 0.0;
    let mut duple_w = 0.0;
    let mut triplet_w = 0.0;

    for o in onsets {
        let pos = o.pos as f64;
        if pos < first_beat || pos > last_beat {
            continue;
        }
        let phase = ((pos - first_beat) / interval).rem_euclid(1.0);
        let bin = ((phase * 12.0).floor() as usize).min(11);
        hist[bin] += o.strength;
        total += o.strength;

        if (phase - 0.5).abs() <= 0.08 {
            duple_w += o.strength;
        } else if (phase - 1.0 / 3.0).abs() <= 0.075 || (phase - 2.0 / 3.0).abs() <= 0.075 {
            triplet_w += o.strength;
        }
    }

    if total > 1e-9 {
        for h in &mut hist {
            *h /= total;
        }
    }
    let triplet_d = triplet_w / 0.30;
    let duple_d = duple_w / 0.16;
    let log_ratio = ((triplet_d + 1e-4) / (duple_d + 1e-4))
        .ln()
        .clamp(-4.0, 4.0)
        / 4.0;
    (hist, log_ratio)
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
    fn two_four_accent_pattern_reports_duple_four_four() {
        let (onsets, samples, bpm, offset) = accent_train(120.0, 48, &[2.0, 1.0], 0.0);
        let est = estimate_meter(&onsets, &samples, SR, bpm, offset, false)
            .expect("expected an estimate");
        assert_eq!(est.notation, "4/4");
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
