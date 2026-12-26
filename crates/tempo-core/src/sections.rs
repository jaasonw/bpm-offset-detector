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
const STEADINESS_SNR_FLOOR: f64 = 3.6;
/// Minimum excess onset concentration above the uniform noise floor for a
/// window to count as steady (prevents sparse/rubato windows near max_bpm
/// from passing on high-BPM window-fill bias).
const STEADINESS_EXCESS_FLOOR: f64 = 0.08;
/// Maximum beat-phase drift (seconds) across an intervening unsteady breakdown
/// for two same-BPM (or octave-equivalent) sections to count as phase-locked
/// (quiet verse/breakdown in a constant-BPM song, rather than a rubato bridge
/// that breaks the grid).
const PHASE_LOCK_TOLERANCE_SECS: f64 = 0.035;
/// Maximum duration (seconds) of a brief internal dip/glitch surrounded by
/// the same tempo on both sides that gets absorbed into the surrounding section.
const MAX_ABSORB_GLITCH_SECS: f64 = 14.0;
/// Maximum duration (seconds) of a trailing/leading unsteady intro or fade-out
/// that gets absorbed into its adjacent steady section.
const MAX_ABSORB_EDGE_SECS: f64 = 18.0;
/// Mean height of a Hamming window (`0.54 - 0.46 cos(...)`).
const HAMMING_MEAN: f64 = 0.54;
/// Full-resolution `GapData` window width in samples.
const GAP_WINDOW_SAMPLES: f64 = 2048.0;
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

    // 2. Despeckle isolated 1- or 2-window glitches surrounded by matching
    // neighbors so brief drum-drops/fills do not fracture steady songs.
    for i in 1..windows.len() - 1 {
        let prev = windows[i - 1].bpm;
        let curr = windows[i].bpm;
        let next = windows[i + 1].bpm;
        if same_tempo_opt(prev, next) && !same_tempo_opt(curr, prev) {
            windows[i].bpm = prev;
        }
    }
    if windows.len() >= 4 {
        for i in 1..windows.len() - 2 {
            let prev = windows[i - 1].bpm;
            let next = windows[i + 2].bpm;
            if prev.is_some()
                && same_tempo_opt(prev, next)
                && (!same_tempo_opt(windows[i].bpm, prev)
                    || !same_tempo_opt(windows[i + 1].bpm, prev))
            {
                windows[i].bpm = prev;
                windows[i + 1].bpm = prev;
            }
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

        // Demote isolated 1-window (6s) steady spikes (e.g. a brief snare-roll
        // riser or fade-out glitch) to unsteady so they cannot spawn bogus
        // 255 BPM sections.
        if bpm_opt.is_none() || w_start == w_end {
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

    // 5. Absorb short unsteady edge intros/outros and brief internal dips
    // sandwiched between matching steady sections, then post-merge adjacent
    // compatible sections until stable.
    loop {
        let mut changed = false;

        // Absorb brief leading/trailing unsteady fade-ins/fade-outs.
        if sections.len() >= 2
            && !sections[0].steady
            && sections[1].steady
            && sections[0].end - sections[0].start <= MAX_ABSORB_EDGE_SECS
        {
            let new_start = sections[0].start;
            sections.remove(0);
            sections[0].start = new_start;
            changed = true;
        }
        if sections.len() >= 2 {
            let last = sections.len() - 1;
            if !sections[last].steady
                && sections[last - 1].steady
                && sections[last].end - sections[last].start <= MAX_ABSORB_EDGE_SECS
            {
                let new_end = sections[last].end;
                sections.pop();
                sections[last - 1].end = new_end;
                changed = true;
            }
        }

        // Absorb brief internal glitches (<= MAX_ABSORB_GLITCH_SECS) OR any
        // unsteady breakdown whose surrounding steady sections stay phase-locked
        // at the same BPM (meaning the beat grid never broke — just a quiet
        // verse/breakdown, unlike a rubato bridge that shifts the beat phase).
        let mut i = 1;
        while i + 1 < sections.len() {
            let dur = sections[i].end - sections[i].start;
            let short_glitch = dur <= MAX_ABSORB_GLITCH_SECS
                && sections[i - 1].steady
                && sections[i + 1].steady
                && sections_compatible(&sections[i - 1], &sections[i + 1]);
            let phase_locked_breakdown = !sections[i].steady
                && sections[i - 1].steady
                && sections[i + 1].steady
                && sections_phase_locked(&sections[i - 1], &sections[i + 1]);
            if short_glitch || phase_locked_breakdown {
                let combined_start = sections[i - 1].start;
                let combined_end = sections[i + 1].end;
                let combined = analyze_section(
                    onsets,
                    samples,
                    sample_rate,
                    combined_start,
                    combined_end,
                    opts,
                );
                sections.splice(i - 1..=i + 1, [combined]);
                changed = true;
            } else {
                i += 1;
            }
        }

        let mut merged: Vec<TempoSection> = Vec::with_capacity(sections.len());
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

    // 6. If only ONE steady section exists (e.g. a constant-BPM song with an
    // ambient intro or long fade-out), collapse to a single full-song section
    // while keeping the steady section's BPM/offset/meter.
    let steady_secs: Vec<&TempoSection> = sections.iter().filter(|s| s.steady).collect();
    if sections.len() > 1 && steady_secs.len() == 1 {
        let mut only = steady_secs[0].clone();
        if only.end - only.start <= MAX_SECTION_ANALYSIS_SECS
            && total_secs > MAX_SECTION_ANALYSIS_SECS
        {
            only = analyze_section_with_refine(
                onsets,
                samples,
                sample_rate,
                only.start,
                only.end,
                0.0,
                total_secs,
                opts,
            );
        }
        only.start = 0.0;
        only.end = total_secs;
        return vec![only];
    }

    // 7. If one dominant steady section covers >= 65% of the track and every
    // other steady section is a short (<= 30s) harmonic alias (e.g. a 23s
    // acoustic intro locking onto 3:2 = 246 BPM of a 164 BPM song), collapse
    // to that dominant section's BPM/offset/meter across the full song.
    if sections.len() > 1 && !steady_secs.is_empty() {
        let dominant = steady_secs
            .iter()
            .max_by(|a, b| (a.end - a.start).total_cmp(&(b.end - b.start)))
            .copied()
            .unwrap();
        let dom_dur = dominant.end - dominant.start;
        if dom_dur >= total_secs * 0.65
            && steady_secs.iter().all(|&s| {
                std::ptr::eq(s, dominant)
                    || (s.end - s.start <= 30.0 && all_harmonically_related(&[dominant, s]))
            })
        {
            let mut only = dominant.clone();
            only.start = 0.0;
            only.end = total_secs;
            return vec![only];
        }
    }

    // 8. Collapse sparse/quiet ballads where every detected steady burst
    // belongs to the same harmonic family (e.g. 114 / 152 / 228 BPM = 3:4:6
    // aliases of a single 76 BPM 6/8 ballad) and less than half the song
    // cleared the steadiness threshold. In that case, analyze the steadiest
    // 60s region instead of showing 5–7 confusing "unsteady" pills.
    let steady_dur: f64 = steady_secs.iter().map(|s| s.end - s.start).sum();
    if sections.len() > 1
        && !steady_secs.is_empty()
        && steady_dur < total_secs * 0.5
        && all_harmonically_related(&steady_secs)
    {
        let best = steady_secs
            .iter()
            .max_by(|a, b| (a.end - a.start).total_cmp(&(b.end - b.start)))
            .unwrap();
        let center = 0.5 * (best.start + best.end);
        let win_start = (center - MAX_SECTION_ANALYSIS_SECS * 0.5).max(0.0);
        let win_end = (win_start + MAX_SECTION_ANALYSIS_SECS).min(total_secs);
        let mut collapsed = analyze_section_with_refine(
            onsets,
            samples,
            sample_rate,
            win_start,
            win_end,
            0.0,
            total_secs,
            opts,
        );
        collapsed.start = 0.0;
        collapsed.end = total_secs;
        return vec![collapsed];
    }

    sections
}

fn all_harmonically_related(steady: &[&TempoSection]) -> bool {
    let Some(base) = steady[0].results.first().map(|r| r.bpm) else {
        return false;
    };
    if base <= 0.0 {
        return false;
    }
    const HARMONICS: [f64; 7] = [1.0, 2.0, 0.5, 1.5, 2.0 / 3.0, 3.0, 1.0 / 3.0];
    steady.iter().skip(1).all(|sec| {
        sec.results.first().is_some_and(|r| {
            let ratio = r.bpm / base;
            HARMONICS
                .iter()
                .any(|&h| (ratio - h).abs() / h <= MERGE_BPM_TOLERANCE)
        })
    })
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

/// True when two steady sections share the same BPM or 2x/0.5x octave (within
/// 0.5%) AND their full-song beat offsets align within
/// `PHASE_LOCK_TOLERANCE_SECS` on the faster half-beat grid (tolerates a
/// clean beat/offbeat flip across a quiet breakdown while still rejecting
/// rubato phase shifts like Golden's 160ms drift on a 488ms beat).
fn sections_phase_locked(a: &TempoSection, b: &TempoSection) -> bool {
    let (Some(ra), Some(rb)) = (a.results.first(), b.results.first()) else {
        return false;
    };
    if ra.bpm <= 0.0 || rb.bpm <= 0.0 {
        return false;
    }
    let ratio = ra.bpm / rb.bpm;
    let same_or_octave = (ratio - 1.0).abs() <= 0.005
        || (ratio - 2.0).abs() <= 0.01
        || (ratio - 0.5).abs() <= 0.0025;
    if !same_or_octave {
        return false;
    }
    let half_grid = 30.0 / ra.bpm.max(rb.bpm);
    let off_a = ra.offset.rem_euclid(half_grid);
    let off_b = rb.offset.rem_euclid(half_grid);
    let diff = (off_a - off_b).abs();
    let wrapped = diff.min((diff - half_grid).abs());
    wrapped <= PHASE_LOCK_TOLERANCE_SECS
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
    let best_interval = xs[best_idx];
    let n = onsets.len() as f64;
    let expected_uniform = 1.5 * n * HAMMING_MEAN * (GAP_WINDOW_SAMPLES / best_interval);
    let excess = (ys[best_idx] - expected_uniform) / n;
    if excess < STEADINESS_EXCESS_FLOOR {
        return None;
    }
    let bpm = sample_rate as f64 * 60.0 / best_interval;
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
    analyze_section_with_refine(onsets, samples, sample_rate, start, end, start, end, opts)
}

#[allow(clippy::too_many_arguments)]
fn analyze_section_with_refine(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    start: f64,
    end: f64,
    refine_start: f64,
    refine_end: f64,
    opts: &DetectOptions,
) -> TempoSection {
    // Cap full-precision analysis to at most MAX_SECTION_ANALYSIS_SECS. For
    // long sections (> 90s, e.g. full songs), start 20% in so quiet drumless
    // acoustic intros do not dominate the BPM scan.
    let dur = end - start;
    let eval_start = if dur > 90.0 {
        (start + dur * 0.2).min(end - MAX_SECTION_ANALYSIS_SECS)
    } else {
        start
    };
    let eval_end = end.min(eval_start + MAX_SECTION_ANALYSIS_SECS);
    let start_samp = (eval_start * sample_rate as f64) as usize;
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

    // When the refine span is longer than the 60s scan slice, refine each
    // candidate's BPM over ALL onsets in [refine_start, refine_end). A 0.1 BPM
    // error is invisible over 60s (~50ms) but drifts >110ms over 3m; testing
    // +/-0.3 BPM + nearest integer over the full span takes ~15ms and locks
    // the beat grid across the entire section.
    if refine_end - refine_start > MAX_SECTION_ANALYSIS_SECS && !results.is_empty() {
        let full_start = (refine_start * sample_rate as f64) as usize;
        let full_end = ((refine_end * sample_rate as f64) as usize).min(samples.len());
        let full_onsets = slice_onsets(onsets, full_start, full_end);
        let max_iv = results
            .iter()
            .map(|r| (sample_rate as f64 * 60.0 / (r.bpm - 0.5).max(1.0) + 1.0) as usize)
            .max()
            .unwrap_or(4096);
        let mut gd = GapData::new(max_iv.max(4096), 0);
        for r in &mut results {
            if r.bpm <= 1.0 {
                continue;
            }
            let base = r.bpm;
            let mut best_bpm = base;
            let mut best_score =
                gd.confidence_for_bpm(&full_onsets, sample_rate as f64 * 60.0 / base);
            for step in -15..=15 {
                let cand = base + step as f64 * 0.02;
                if cand < opts.min_bpm || cand > opts.max_bpm {
                    continue;
                }
                let s = gd.confidence_for_bpm(&full_onsets, sample_rate as f64 * 60.0 / cand);
                if s > best_score {
                    best_score = s;
                    best_bpm = cand;
                }
            }
            let rounded = best_bpm.round();
            if (best_bpm - rounded).abs() <= 0.05
                && rounded >= opts.min_bpm
                && rounded <= opts.max_bpm
            {
                let s_round =
                    gd.confidence_for_bpm(&full_onsets, sample_rate as f64 * 60.0 / rounded);
                if s_round >= best_score * 0.99 {
                    best_bpm = rounded;
                }
            }
            r.bpm = best_bpm;
        }
    }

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
            r.offset = (eval_start + r.offset).rem_euclid(interval);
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
    fn silent_bridge_with_phase_shift_splits_around_unsteady_middle() {
        let total_s = 80.0;
        let mut samples = vec![0.0f32; (total_s * SR as f64) as usize];
        let mut onsets = Vec::new();
        add_clicks(&mut samples, &mut onsets, 0.2, 24.0, 130.0);
        // 24s..52s (28s): rubato/silent bridge that shifts the beat phase by ~quarter-beat
        // (115ms away from both beat and offbeat at 130 BPM).
        let interval = 60.0_f64 / 130.0;
        let resume = 0.2 + (52.0 / interval).ceil() * interval + interval * 0.25;
        add_clicks(&mut samples, &mut onsets, resume, total_s, 130.0);

        let sections = detect_sections(&onsets, &samples, SR, &DetectOptions::default());
        assert_eq!(sections.len(), 3, "sections: {sections:?}");
        assert!(sections[0].steady);
        assert!(!sections[1].steady);
        assert!(sections[2].steady);
        assert!((sections[0].results[0].bpm - 130.0).abs() < 1.0);
        assert!((sections[2].results[0].bpm - 130.0).abs() < 1.0);
    }

    #[test]
    fn phase_locked_quiet_breakdown_merges_into_one_section() {
        let total_s = 70.0;
        let interval = 60.0_f64 / 130.0;
        let mut samples = vec![0.0f32; (total_s * SR as f64) as usize];
        let mut onsets = Vec::new();
        add_clicks(&mut samples, &mut onsets, 0.2, 24.0, 130.0);
        // 24s..46s: quiet breakdown, then resumes on the exact same beat grid.
        let resume = 0.2 + (46.0 / interval).ceil() * interval;
        add_clicks(&mut samples, &mut onsets, resume, 70.0, 130.0);

        let sections = detect_sections(&onsets, &samples, SR, &DetectOptions::default());
        assert_eq!(sections.len(), 1, "sections: {sections:?}");
        assert!(sections[0].steady);
        assert!((sections[0].results[0].bpm - 130.0).abs() < 1.0);
    }
}
