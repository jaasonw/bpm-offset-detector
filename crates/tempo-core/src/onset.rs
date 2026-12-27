//! Complex-domain onset detection.
//!
//! Reimplements (not a line-for-line port of, since the reference C++
//! delegates this to `aubio`) the "complex domain" onset detection method:
//! per FFT bin, predicts the next frame's complex spectrum from the
//! magnitude of the previous frame and a linear extrapolation of the
//! previous two frames' phase, and sums the magnitude of the prediction
//! error across bins as the onset detection function (ODF). Peaks in a
//! median-adaptive-thresholded ODF, subject to a minimum inter-onset
//! interval, become onsets, with sub-hop position refinement via parabolic
//! interpolation of the ODF around each peak.
//!
//! Differences from `aubio`'s complex mode (0.4.9): no spectral whitening,
//! log compression, ODF smoothing or -70 dB silence gate.
//!
//! The adaptive threshold follows the 2016 report's §3.2.2 formula
//! (`median(D(w)) + α⟨D(w)⟩` over `w = {n-5..n+1}`) rather than a
//! multiplicative one — see `THRESHOLD_MEAN_WEIGHT` for why that distinction
//! decides whether real music yields hundreds of onsets or almost none.

use crate::Onset;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

const WINDOW_SIZE: usize = 1024;
const HOP_SIZE: usize = WINDOW_SIZE / 4; // 256
/// Adaptive-threshold window, per the 2016 report's §3.2.2: the frames
/// `{n-5, ..., n+1}` — deliberately asymmetric (five frames of history, one
/// of lookahead), so the threshold is set mostly by what came *before* the
/// candidate rather than by its own post-transient decay.
const THRESHOLD_WINDOW_PRE: usize = 5;
const THRESHOLD_WINDOW_POST: usize = 1;
/// Weighting factor on the window mean in the threshold (`α` in the paper's
/// `δt(n) = median(D(w)) + α⟨D(w)⟩`).
///
/// This additive form matters far more than it looks. The complex-domain ODF
/// of real music sits on a large sustained baseline (spectral flux from
/// held notes/reverb never returns to zero), and genuine transients rise
/// only modestly above their local neighbourhood — measured across the
/// regression fixtures, even the *loudest* transient in a track is often
/// under 1.8x its local median, and on heavily-limited masters the maximum
/// is ~1.5x. A multiplicative threshold (previously `median * 1.5`)
/// therefore rejects almost every real onset: it yielded 1-60 onsets per
/// 60s across the fixture set, and exactly 1 on a brickwalled master, which
/// starved every downstream stage (BPM scan, offset phase, meter) and in the
/// worst case tripped the "<2 onsets" fallback into reporting a fixed
/// 100 BPM. The paper's additive form is ~1.1x the median when median ≈ mean,
/// and recovers 450-550 onsets/60s uniformly across the same material.
const THRESHOLD_MEAN_WEIGHT: f64 = 0.1;
const ODF_FLOOR: f64 = 1e-6; // rejects digital silence only; not the report's -70 dB gate
const MIN_INTER_ONSET_SECONDS: f64 = 0.02; // aubio's library default is 50ms
/// STFT-based onset detection has inherent analysis latency: the ODF only
/// reacts once a transient has entered the (1024-sample) analysis window,
/// so the frame that wins the peak-picking competition is systematically
/// *earlier*, in raw `frame_index * HOP_SIZE` terms, than the transient
/// itself (the window covering the transient starts before the transient
/// occurs). Empirically calibrated against synthetic click transients (see
/// `onset::tests::detects_onsets_near_true_click_positions`): reported
/// positions are corrected forward by this many samples. Residual jitter
/// of about one hop (256 samples, ~5.8ms at 44.1kHz) after correction is
/// expected and is well within what the downstream Hamming-windowed gap
/// confidence (window half-width up to 1024 samples) tolerates.
const ANALYSIS_DELAY_SAMPLES: f64 = 600.0;

pub(crate) fn find_onsets(samples: &[f32], sample_rate: u32) -> Vec<Onset> {
    let odf = onset_detection_function(samples);
    let mut onsets = pick_peaks(&odf, sample_rate);

    // Normalize ODF peak heights to a mean strength of 1.0, so strengths
    // express relative accent (this onset vs typical onsets in the same
    // audio) rather than an absolute spectral magnitude. The main pipeline
    // deliberately uses constant weights (see gapdata.rs); strengths exist
    // for the BPM ranking passes and meter estimation.
    if !onsets.is_empty() {
        let mean = onsets.iter().map(|o| o.strength).sum::<f64>() / onsets.len() as f64;
        if mean > 0.0 {
            for o in onsets.iter_mut() {
                o.strength /= mean;
            }
        }
    }

    onsets
}

/// Computes the complex-domain onset detection function, one value per hop.
///
/// Uses unit-phasor algebra (`predicted = z_{n-1} * u_{n-1} * conj(u_{n-2})`)
/// in `f32` with preallocated buffers so each frame requires zero heap
/// allocations and zero transcendental (`atan2`/`sin`/`cos`) calls.
fn onset_detection_function(samples: &[f32]) -> Vec<f64> {
    let num_frames = samples.len();
    if num_frames < WINDOW_SIZE {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(WINDOW_SIZE);

    let mut window = [0.0f32; WINDOW_SIZE];
    hann_window(&mut window);

    let num_bins = WINDOW_SIZE / 2 + 1;
    let mut buffer = vec![Complex32::new(0.0, 0.0); WINDOW_SIZE];
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut prev_z = vec![Complex32::new(0.0, 0.0); num_bins];
    let mut prev_u = vec![Complex32::new(1.0, 0.0); num_bins];
    let mut prev_prev_u = vec![Complex32::new(1.0, 0.0); num_bins];

    let total_hops = (num_frames - WINDOW_SIZE) / HOP_SIZE + 1;
    let mut odf = Vec::with_capacity(total_hops);
    let mut pos = 0usize;
    let mut frame_index = 0usize;
    while pos + WINDOW_SIZE <= num_frames {
        let slice = &samples[pos..pos + WINDOW_SIZE];
        for (dst, (&s, &w)) in buffer.iter_mut().zip(slice.iter().zip(window.iter())) {
            *dst = Complex32::new(s * w, 0.0);
        }
        fft.process_with_scratch(&mut buffer, &mut scratch);

        // Need two prior frames (n-1, n-2) to linearly extrapolate phase,
        // so the first two frames contribute no ODF value.
        let value = if frame_index >= 2 {
            let mut sum = 0.0f64;
            for k in 0..num_bins {
                let predicted = prev_z[k] * prev_u[k] * prev_prev_u[k].conj();
                let diff = buffer[k] - predicted;
                sum += (diff.re * diff.re + diff.im * diff.im).sqrt() as f64;
            }
            sum
        } else {
            0.0
        };
        odf.push(value);

        // Shift frame history in-place with zero allocations.
        std::mem::swap(&mut prev_prev_u, &mut prev_u);
        for k in 0..num_bins {
            let z = buffer[k];
            prev_z[k] = z;
            let norm_sq = z.re * z.re + z.im * z.im;
            prev_u[k] = if norm_sq > 1e-24 {
                let inv = norm_sq.sqrt().recip();
                Complex32::new(z.re * inv, z.im * inv)
            } else {
                Complex32::new(1.0, 0.0)
            };
        }

        pos += HOP_SIZE;
        frame_index += 1;
    }

    odf
}

fn hann_window(out: &mut [f32]) {
    let n = out.len();
    for (i, v) in out.iter_mut().enumerate() {
        *v = (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32;
    }
}

/// Picks peaks in `odf` using a median-filtered adaptive threshold, a
/// wide-window local maximum check, and minimum inter-onset interval,
/// converting frame indices to sample positions (with parabolic sub-hop
/// refinement).
///
/// The local-max window matches the minimum inter-onset radius rather than
/// just the immediate neighbors: the complex-domain ODF "rings" for 1-2
/// frames after a genuine transient (a second, smaller bump right after
/// the true peak), and a narrow immediate-neighbor local-max check can let
/// that secondary bump register as its own local max, get accepted first,
/// and then have the minimum-inter-onset filter suppress the *real* peak
/// that follows. Requiring `odf[n]` to be the maximum over a wider window
/// makes only the single dominant peak per transient pass, independent of
/// the minimum-inter-onset filter (which still guards against separate,
/// genuinely close-together onsets from different transients).
fn pick_peaks(odf: &[f64], sample_rate: u32) -> Vec<Onset> {
    if odf.len() < THRESHOLD_WINDOW_PRE + THRESHOLD_WINDOW_POST + 3 {
        return Vec::new();
    }

    let min_inter_onset_hops = ((sample_rate as f64 * MIN_INTER_ONSET_SECONDS) / HOP_SIZE as f64)
        .round()
        .max(1.0) as usize;
    let peak_radius = min_inter_onset_hops;

    let mut onsets = Vec::new();
    let mut last_onset_frame: Option<usize> = None;

    for n in 1..odf.len() - 1 {
        // Adaptive threshold over the paper's asymmetric window (§3.2.2):
        // `median(D(w)) + α⟨D(w)⟩`. The candidate frame is included in the
        // window, as in the paper — with a 7-frame window a lone peak is the
        // window maximum, so it barely shifts the median, and it moves the
        // mean by only α/7 of its own height.
        let window_lo = n.saturating_sub(THRESHOLD_WINDOW_PRE);
        let window_hi = (n + THRESHOLD_WINDOW_POST + 1).min(odf.len());
        let window = &odf[window_lo..window_hi];
        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let threshold = median(window) + THRESHOLD_MEAN_WEIGHT * mean + ODF_FLOOR;

        let peak_lo = n.saturating_sub(peak_radius);
        let peak_hi = (n + peak_radius + 1).min(odf.len());
        let is_local_max = odf[peak_lo..peak_hi].iter().all(|&v| v <= odf[n]);

        let clears_threshold = odf[n] > threshold;
        let clears_min_ioi = last_onset_frame.is_none_or(|last| n - last >= min_inter_onset_hops);

        if is_local_max && clears_threshold && clears_min_ioi {
            let frac = parabolic_offset(odf[n - 1], odf[n], odf[n + 1]);
            let frame_pos = (n as f64 + frac) * HOP_SIZE as f64 + ANALYSIS_DELAY_SAMPLES;
            // Strength = ODF peak height (normalized later by find_onsets);
            // it approximates the onset's accent/perceptual salience.
            onsets.push(Onset::new(frame_pos.max(0.0) as usize, odf[n]));
            last_onset_frame = Some(n);
        }
    }

    onsets
}

fn median(values: &[f64]) -> f64 {
    // Window is at most THRESHOLD_WINDOW_PRE + THRESHOLD_WINDOW_POST + 1 = 7,
    // so sort on the stack with zero heap allocations.
    let n = values.len();
    let mut buf = [0.0f64; THRESHOLD_WINDOW_PRE + THRESHOLD_WINDOW_POST + 1];
    buf[..n].copy_from_slice(values);
    let slice = &mut buf[..n];
    slice.sort_by(|a, b| a.total_cmp(b));
    let mid = n / 2;
    if n.is_multiple_of(2) {
        (slice[mid - 1] + slice[mid]) / 2.0
    } else {
        slice[mid]
    }
}

/// Estimates the sub-frame peak offset (roughly in `[-0.5, 0.5]` hops) via
/// a parabola fit through three consecutive ODF values centered on a local
/// maximum.
fn parabolic_offset(y_prev: f64, y_curr: f64, y_next: f64) -> f64 {
    let denom = y_prev - 2.0 * y_curr + y_next;
    if denom.abs() < 1e-12 {
        0.0
    } else {
        0.5 * (y_prev - y_next) / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Silence with a short decaying pulse (sharp attack, smooth linear
    /// decay) at each position in `positions` — a strong broadband
    /// transient at the attack, with no secondary transient at the
    /// (gradual) release.
    fn click_signal(num_frames: usize, positions: &[usize], click_len: usize) -> Vec<f32> {
        let mut samples = vec![0.0f32; num_frames];
        for &pos in positions {
            for i in 0..click_len {
                if pos + i < num_frames {
                    samples[pos + i] = (1.0 - i as f32 / click_len as f32).max(0.0);
                }
            }
        }
        samples
    }

    #[test]
    fn detects_no_onsets_in_silence() {
        let samples = vec![0.0f32; 44100];
        let onsets = find_onsets(&samples, 44100);
        assert!(
            onsets.is_empty(),
            "expected no onsets in silence, got {}",
            onsets.len()
        );
    }

    #[test]
    fn detects_onsets_near_true_click_positions() {
        let sample_rate = 44100u32;
        let interval = 20000usize;
        let true_positions: Vec<usize> = (0..10).map(|i| 5000 + i * interval).collect();
        let num_frames = true_positions.last().unwrap() + interval;
        let samples = click_signal(num_frames, &true_positions, 400);

        let onsets = find_onsets(&samples, sample_rate);

        assert!(
            onsets.len() >= true_positions.len() - 1 && onsets.len() <= true_positions.len() + 1,
            "expected close to {} onsets, got {}",
            true_positions.len(),
            onsets.len()
        );

        // Every true click position should have a detected onset within
        // about 1.5 hops (384 samples, ~8.7ms at 44.1kHz) after analysis-
        // delay correction — see `ANALYSIS_DELAY_SAMPLES`'s doc comment for
        // why some residual jitter on this order is expected.
        for &true_pos in &true_positions {
            let closest = onsets
                .iter()
                .map(|o| (o.pos as i64 - true_pos as i64).abs())
                .min()
                .unwrap();
            assert!(
                closest <= (HOP_SIZE as i64 * 3 / 2),
                "no detected onset within 1.5 hops of true position {true_pos} (closest = {closest})"
            );
        }
    }
}
