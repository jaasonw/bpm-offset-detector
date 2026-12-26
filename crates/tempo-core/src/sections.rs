//! Multi-section / variable-BPM detection via sliding-window segmentation.
//!
//! Runs the BPM scanner across overlapping short windows of the already-detected
//! onsets, measures excess onset concentration above the uniform noise floor to
//! separate steady sections from rubato/silent bridges, merges consistent
//! adjacent windows (including 2x/0.5x octave-equivalent windows), and runs
//! full-precision BPM, offset, and meter detection on each resulting section.

use crate::bpm::calculate_bpm_with_context;
use crate::gapdata::GapData;
use crate::meter::{estimate_meter, MeterEstimate};
use crate::offset::calculate_offset;
use crate::polyfit::{polyfit_cubic, polyval};
use crate::{DetectOptions, Onset, TempoResult};

/// Sliding analysis window length in seconds.
const WINDOW_SECS: f64 = 16.0;
/// Hop between consecutive sliding windows in seconds.
const HOP_SECS: f64 = 6.0;
/// Songs shorter than this are analyzed as a single section.
const MIN_MULTI_SECTION_SECS: f64 = 28.0;
/// Minimum onsets required in a window before attempting BPM detection.
const MIN_WINDOW_ONSETS: usize = 12;
/// Multiplicative BPM step (1.5%) used during the fast sliding-window
/// segmentation pass (~126 intervals across 40–260 BPM instead of ~1,750
/// linear intervals — ~14x faster, with final sections still run at full
/// precision).
const COARSE_BPM_STEP: f64 = 1.015;
const COARSE_DOWNSAMPLE: u32 = 4;
/// Minimum peak-to-stddev SNR on the detrended coarse interval curve for a
/// window to count as having a steady periodic beat.
const STEADINESS_SNR_FLOOR: f64 = 3.2;
/// Maximum duration (seconds) passed into full-precision BPM/offset/meter
/// analysis for a single section so long 3–5 minute sections stay sub-second.
const MAX_SECTION_ANALYSIS_SECS: f64 = 60.0;
/// Relative BPM tolerance for merging adjacent windows into one section.
const MERGE_BPM_TOLERANCE: f64 = 0.03;

/// One contiguous tempo section of an audio track.
#[derive(Debug, Clone, PartialEq)]
pub struct TempoSection {
    /// Section start time in seconds from the start of the audio.
    pub start: f64,
    /// Section end time in seconds from the start of the audio.
    pub end: f64,
    /// Top BPM/offset/fitness candidates for this section (empty when
    /// `steady` is false). Offsets are wrapped into `[0, beat_interval)` in
    /// full-song time so the beat grid aligns across the track.
    pub results: Vec<TempoResult>,
    /// Experimental time-signature estimate for this section, if steady.
    pub meter: Option<MeterEstimate>,
    /// True when the section has a clear periodic beat; false for rubato,
    /// ambient, or silent passages.
    pub steady: bool,
}

#[derive(Debug, Clone, Copy)]
struct WindowSample {
    center: f64,
    bpm: Option<f64>,
}

/// Detects one or more tempo sections across `samples` using precomputed
/// `onsets`. Constant-BPM tracks collapse to a single `[0, duration]` section;
/// variable-BPM tracks return each steady section and unsteady/rubato bridge.
pub(crate) fn detect_sections(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    opts: &DetectOptions,
) -> Vec<TempoSection> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let total_secs = samples.len() as f64 / sample_rate as f64;
    if total_secs < MIN_MULTI_SECTION_SECS || onsets.len() < MIN_WINDOW_ONSETS {
        return vec![analyze_section(
            onsets,
            samples,
            sample_rate,
            0.0,
            total_secs,
            opts,
        )];
    }

    let max_interval = (sample_rate as f64 * 60.0 / opts.min_bpm + 0.5) as usize;
    let mut gapdata = GapData::new(max_interval.max(4096), COARSE_DOWNSAMPLE);

    // 1. Evaluate overlapping windows across the full song using the fast
    // coarse scanner (one reusable GapData, ~10x faster than full scans).
    let mut windows = Vec::new();
    let mut start_s = 0.0;
    while start_s + WINDOW_SECS <= total_secs + 0.5 {
        let end_s = (start_s + WINDOW_SECS).min(total_secs);
        let start_samp = (start_s * sample_rate as f64) as usize;
        let end_samp = ((end_s * sample_rate as f64) as usize).min(samples.len());
        let win_onsets = slice_onsets(onsets, start_samp, end_samp);

        let bpm = if win_onsets.len() >= MIN_WINDOW_ONSETS {
            scan_coarse_window(
                &mut gapdata,
                &win_onsets,
                sample_rate,
                opts.min_bpm,
                opts.max_bpm,
            )
            .and_then(|(b, snr)| {
                if snr >= STEADINESS_SNR_FLOOR {
                    Some(b)
                } else {
                    None
                }
            })
        } else {
            None
        };

        windows.push(WindowSample {
            center: 0.5 * (start_s + end_s),
            bpm,
        });
        start_s += HOP_SECS;
    }

    if windows.len() < 3 {
        return vec![analyze_section(
            onsets,
            samples,
            sample_rate,
            0.0,
            total_secs,
            opts,
        )];
    }

    // 2. Despeckle isolated 1-window glitches surrounded by matching neighbors.
    for i in 1..windows.len() - 1 {
        let prev = windows[i - 1].bpm;
        let curr = windows[i].bpm;
        let next = windows[i + 1].bpm;
        if same_tempo_opt(prev, next) && !same_tempo_opt(curr, prev) {
            windows[i].bpm = prev;
        }
    }

    // 3. Group consecutive windows with matching tempo (or matching unsteady).
    let mut runs: Vec<(usize, usize, Option<f64>)> = Vec::new();
    let mut run_start = 0usize;
    let mut run_bpm = windows[0].bpm;
    for (i, w) in windows.iter().enumerate().skip(1) {
        if !same_tempo_opt(w.bpm, run_bpm) {
            runs.push((run_start, i - 1, run_bpm));
            run_start = i;
            run_bpm = w.bpm;
        }
    }
    runs.push((run_start, windows.len() - 1, run_bpm));

    // If the whole song is one steady run, return a single full-song section.
    if runs.len() == 1 {
        return vec![analyze_section(
            onsets,
            samples,
            sample_rate,
            0.0,
            total_secs,
            opts,
        )];
    }

    // 4. Convert window runs into contiguous [start, end) second intervals
    // using midpoints between adjacent window centers, then analyze each run.
    let mut sections = Vec::with_capacity(runs.len());
    for (idx, &(w_start, w_end, bpm_opt)) in runs.iter().enumerate() {
        let sec_start = if idx == 0 {
            0.0
        } else {
            0.5 * (windows[runs[idx - 1].1].center + windows[w_start].center)
        };
        let sec_end = if idx + 1 == runs.len() {
            total_secs
        } else {
            0.5 * (windows[w_end].center + windows[runs[idx + 1].0].center)
        };

        if bpm_opt.is_none() {
            sections.push(TempoSection {
                start: sec_start,
                end: sec_end,
                results: Vec::new(),
                meter: None,
                steady: false,
            });
        } else {
            sections.push(analyze_section(
                onsets,
                samples,
                sample_rate,
                sec_start,
                sec_end,
                opts,
            ));
        }
    }

    // 5. Post-merge adjacent sections that belong to the same tempo family
    // (including when a short section locked onto its #2 alias, e.g. 184.5 vs
    // 123.0), looping until stable so cascading merges complete.
    loop {
        let mut merged: Vec<TempoSection> = Vec::with_capacity(sections.len());
        let mut changed = false;
        for sec in sections {
            let should_merge = merged
                .last()
                .is_some_and(|prev| sections_compatible(prev, &sec));
            if should_merge {
                let prev = merged.pop().unwrap();
                let combined = if prev.steady {
                    analyze_section(onsets, samples, sample_rate, prev.start, sec.end, opts)
                } else {
                    TempoSection {
                        start: prev.start,
                        end: sec.end,
                        results: Vec::new(),
                        meter: None,
                        steady: false,
                    }
                };
                merged.push(combined);
                changed = true;
            } else {
                merged.push(sec);
            }
        }
        sections = merged;
        if !changed {
            break;
        }
    }

    sections
}

fn sections_compatible(a: &TempoSection, b: &TempoSection) -> bool {
    match (a.steady, b.steady) {
        (false, false) => true,
        (true, true) => {
            for ra in a.results.iter().take(2) {
                for rb in b.results.iter().take(2) {
                    if same_tempo(ra.bpm, rb.bpm) {
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Fast coarse BPM + peak-to-stddev SNR for one sliding window, scanning
/// log-spaced BPM candidates (`COARSE_BPM_STEP`) for ~14x speedup.
fn scan_coarse_window(
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
    min_bpm: f64,
    max_bpm: f64,
) -> Option<(f64, f64)> {
    if max_bpm <= min_bpm {
        return None;
    }

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut bpm = min_bpm;
    while bpm <= max_bpm {
        let interval = (sample_rate as f64 * 60.0 / bpm + 0.5) as usize;
        xs.push(interval as f64);
        ys.push(gapdata.confidence_for_interval(onsets, interval).max(0.001));
        bpm *= COARSE_BPM_STEP;
    }
    if xs.len() < 8 {
        return None;
    }

    let coefs = polyfit_cubic(&xs, &ys);
    let mut detrended = Vec::with_capacity(xs.len());
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let d = y - polyval(&coefs, x);
        detrended.push(d);
        if d > best_val {
            best_val = d;
            best_idx = i;
        }
    }

    let mean = detrended.iter().sum::<f64>() / detrended.len() as f64;
    let var = detrended
        .iter()
        .map(|&d| (d - mean) * (d - mean))
        .sum::<f64>()
        / detrended.len() as f64;
    let std = var.sqrt();
    if std <= 1e-9 {
        return None;
    }

    let snr = (best_val - mean) / std;
    let bpm = sample_rate as f64 * 60.0 / xs[best_idx];
    Some((bpm, snr))
}

fn same_tempo_opt(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_tempo(x, y),
        _ => false,
    }
}

/// True when two BPMs match within `MERGE_BPM_TOLERANCE` or are 2x / 0.5x
/// octave equivalents (prevents a transient octave flip from splitting a
/// steady song into false sections).
fn same_tempo(a: f64, b: f64) -> bool {
    if a <= 0.0 || b <= 0.0 {
        return false;
    }
    let ratio = a / b;
    (ratio - 1.0).abs() <= MERGE_BPM_TOLERANCE
        || (ratio - 2.0).abs() <= MERGE_BPM_TOLERANCE * 2.0
        || (ratio - 0.5).abs() <= MERGE_BPM_TOLERANCE * 0.5
}

fn slice_onsets(onsets: &[Onset], start_samp: usize, end_samp: usize) -> Vec<Onset> {
    onsets
        .iter()
        .filter(|o| o.pos >= start_samp && o.pos < end_samp)
        .map(|o| Onset::new(o.pos - start_samp, o.strength))
        .collect()
}

fn analyze_section(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    start: f64,
    end: f64,
    opts: &DetectOptions,
) -> TempoSection {
    // Cap full-precision analysis to at most MAX_SECTION_ANALYSIS_SECS from
    // the start of the section so long steady tracks stay fast.
    let eval_end = end.min(start + MAX_SECTION_ANALYSIS_SECS);
    let start_samp = (start * sample_rate as f64) as usize;
    let end_samp = ((eval_end * sample_rate as f64) as usize).min(samples.len());
    let slice = &samples[start_samp..end_samp];
    let sec_onsets = slice_onsets(onsets, start_samp, end_samp);

    if sec_onsets.len() < 2 || slice.is_empty() {
        return TempoSection {
            start,
            end,
            results: Vec::new(),
            meter: None,
            steady: false,
        };
    }

    let (mut results, triplet_feel) = calculate_bpm_with_context(&sec_onsets, sample_rate, opts);
    calculate_offset(slice, sample_rate, &mut results);

    let meter = results.first().and_then(|top| {
        estimate_meter(
            &sec_onsets,
            slice,
            sample_rate,
            top.bpm,
            top.offset,
            triplet_feel,
        )
    });

    // Convert slice-relative offsets to full-song beat phase in [0, interval).
    for r in &mut results {
        if r.bpm > 0.0 {
            let interval = 60.0 / r.bpm;
            r.offset = (start + r.offset).rem_euclid(interval);
        }
    }

    TempoSection {
        start,
        end,
        results,
        meter,
        steady: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 44100;

    fn add_clicks(
        samples: &mut [f32],
        onsets: &mut Vec<Onset>,
        start_s: f64,
        end_s: f64,
        bpm: f64,
    ) {
        let interval = SR as f64 * 60.0 / bpm;
        let mut pos = start_s * SR as f64;
        let end_samp = end_s * SR as f64;
        let mut k = 0usize;
        while pos < end_samp {
            let p = pos.round() as usize;
            let strength = if k.is_multiple_of(4) { 2.0 } else { 1.0 };
            onsets.push(Onset::new(p, strength));
            for i in 0..200 {
                if p + i < samples.len() {
                    samples[p + i] = (strength as f32) * (1.0 - i as f32 / 200.0);
                }
            }
            pos += interval;
            k += 1;
        }
    }

    #[test]
    fn constant_bpm_song_collapses_to_single_section() {
        let total_s = 60.0;
        let mut samples = vec![0.0f32; (total_s * SR as f64) as usize];
        let mut onsets = Vec::new();
        add_clicks(&mut samples, &mut onsets, 0.2, total_s, 128.0);

        let sections = detect_sections(&onsets, &samples, SR, &DetectOptions::default());
        assert_eq!(sections.len(), 1);
        assert!(sections[0].steady);
        assert!((sections[0].results[0].bpm - 128.0).abs() < 0.5);
    }

    #[test]
    fn step_bpm_change_splits_into_two_sections() {
        let total_s = 60.0;
        let mut samples = vec![0.0f32; (total_s * SR as f64) as usize];
        let mut onsets = Vec::new();
        add_clicks(&mut samples, &mut onsets, 0.2, 30.0, 120.0);
        add_clicks(&mut samples, &mut onsets, 30.0, 60.0, 165.0);

        let sections = detect_sections(&onsets, &samples, SR, &DetectOptions::default());
        assert_eq!(sections.len(), 2, "sections: {sections:?}");
        assert!((sections[0].results[0].bpm - 120.0).abs() < 1.0);
        assert!((sections[1].results[0].bpm - 165.0).abs() < 1.0);
        assert!((sections[0].end - 30.0).abs() < 5.0);
    }

    #[test]
    fn silent_bridge_splits_around_unsteady_middle() {
        let total_s = 70.0;
        let mut samples = vec![0.0f32; (total_s * SR as f64) as usize];
        let mut onsets = Vec::new();
        add_clicks(&mut samples, &mut onsets, 0.2, 24.0, 130.0);
        // 24s..46s: no beats (unsteady / silent bridge)
        add_clicks(&mut samples, &mut onsets, 46.0, 70.0, 130.0);

        let sections = detect_sections(&onsets, &samples, SR, &DetectOptions::default());
        assert_eq!(sections.len(), 3, "sections: {sections:?}");
        assert!(sections[0].steady);
        assert!(!sections[1].steady);
        assert!(sections[2].steady);
        assert!((sections[0].results[0].bpm - 130.0).abs() < 1.0);
        assert!((sections[2].results[0].bpm - 130.0).abs() < 1.0);
    }
}
