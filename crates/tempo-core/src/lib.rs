//! `tempo-core`: a pure, dependency-light tempo (BPM) and beat-offset
//! detector, based on Bram van de Wetering's "Non-causal Beat Tracking for
//! Rhythm Games" (`original-paper/report.pdf`) and its implementation in
//! `original/FindTempo_standalone.cpp`. The interval scan follows that
//! method; several other stages do not. The "Notes on fidelity" section of
//! `README.md` lists every deviation.
//!
//! This crate has no file I/O and no threading dependency, so it compiles
//! cleanly to WebAssembly: callers supply already-decoded mono `f32` PCM
//! samples (e.g. from `symphonia` natively, or from the Web Audio API's
//! `decodeAudioData` in the web app) and get back tempo candidates.

mod bpm;
mod gapdata;
mod interval;
mod meter;
mod meter_model;
mod offset;
mod onset;
mod polyfit;
mod sections;
mod tcn;
mod window;

pub use meter::{extract_meter_features, MeterEstimate, METER_FEATURE_DIM};
pub use polyfit::{polyfit_cubic, polyval};
pub use sections::TempoSection;

/// A single detected onset (the start of a sound), at a sample position
/// with a strength weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onset {
    /// Position of the onset, in samples from the start of the audio.
    pub pos: usize,
    /// Relative accent/salience of the onset (mean 1.0 across a detection
    /// run, from ODF peak height). The BPM scan deliberately ignores this
    /// and votes with constant weight (the paper found constant strengths
    /// more accurate for the scan); strengths are used only by the BPM
    /// ranking passes and meter estimation, where accent structure is the
    /// relevant signal.
    pub strength: f64,
}

impl Onset {
    pub fn new(pos: usize, strength: f64) -> Self {
        Onset { pos, strength }
    }
}

/// One candidate tempo result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoResult {
    /// Beats per minute.
    pub bpm: f64,
    /// Position of the first beat, in seconds from the start of the audio.
    pub offset: f64,
    /// Relative confidence score (higher is better; not normalized to any
    /// fixed range).
    pub fitness: f64,
}

/// Options controlling tempo detection.
#[derive(Debug, Clone, Copy)]
pub struct DetectOptions {
    /// Slowest BPM considered. Default: 40.0 (widened from the reference
    /// implementation's 89.0 — slower songs otherwise get reported as their
    /// in-range octave multiples, e.g. a 68 BPM song detected as 136).
    pub min_bpm: f64,
    /// Fastest BPM considered. Default: 260.0 (reference used 205.0; 260
    /// keeps the shortest beat interval far above the 2048-sample analysis
    /// window, so there's no algorithmic constraint anywhere near this).
    pub max_bpm: f64,
    /// When true (default), accent-based passes may override the scan's
    /// ranking: 3:1 subharmonic, 3:2 demotion and promotion, 4:3 demotion,
    /// and 2:1 octave preference (see `bpm.rs`). When false, all five are
    /// skipped. This does not restore reference behavior: onset detection,
    /// fitness normalization and offset selection still differ.
    pub subharmonic_preference: bool,
}

impl Default for DetectOptions {
    fn default() -> Self {
        DetectOptions {
            min_bpm: 40.0,
            max_bpm: 260.0,
            subharmonic_preference: true,
        }
    }
}

/// Detects tempo candidates (BPM + fitness only, `offset` left at `0.0`)
/// directly from a precomputed list of onsets. Useful for testing the
/// BPM-finding logic without decoding or analyzing real audio.
pub fn calculate_bpm(onsets: &[Onset], sample_rate: u32, opts: &DetectOptions) -> Vec<TempoResult> {
    bpm::calculate_bpm(onsets, sample_rate, opts)
}

/// Fills in the `offset` field of each candidate in `results` from the
/// raw mono samples (the beat phase is chosen by waveform leading-edge
/// energy; see `offset::slopes_best_phase`).
pub fn calculate_offset(samples: &[f32], sample_rate: u32, results: &mut [TempoResult]) {
    offset::calculate_offset(samples, sample_rate, results);
}

/// Runs the full pipeline: onset detection (complex-domain) over `samples`,
/// then BPM detection, then offset detection. This is the primary entry
/// point for real audio.
pub fn detect(samples: &[f32], sample_rate: u32, opts: &DetectOptions) -> Vec<TempoResult> {
    detect_with_onsets(samples, sample_rate, opts).1
}

/// Extra context from a detection run, for downstream analysis.
#[derive(Debug, Clone, Copy, Default)]
pub struct DetectionContext {
    /// True when the 3:1 subharmonic pass or the 3:2 compound pass changed
    /// the top candidate — i.e. the song shows triplet (compound-meter)
    /// subdivision evidence. Meter estimation uses this to report a duple
    /// grouping as 6/8 or 12/8.
    pub triplet_feel: bool,
}

/// Like [`detect`], but also returns the detected onsets and a context
/// object, for callers that want to run further analysis (e.g.
/// [`estimate_meter`]) without re-running onset detection.
pub fn detect_with_onsets(
    samples: &[f32],
    sample_rate: u32,
    opts: &DetectOptions,
) -> (Vec<Onset>, Vec<TempoResult>, DetectionContext) {
    let onsets = onset::find_onsets(samples, sample_rate);
    if let Some(acts) = tcn::run_neural_tracker(samples, sample_rate) {
        if let Some((mut results, coh)) = tcn::decode_bpm_offset(&acts.beat, opts) {
            if coh >= 0.40 {
                let dur = samples.len() as f64 / sample_rate as f64;
                tcn::snap_results_to_transients(samples, sample_rate, 0.0, dur, &mut results);
                return (
                    onsets,
                    results,
                    DetectionContext {
                        triplet_feel: false,
                    },
                );
            }
        }
    }
    let (mut results, triplet_feel) = bpm::calculate_bpm_with_context(&onsets, sample_rate, opts);
    calculate_offset(samples, sample_rate, &mut results);
    (onsets, results, DetectionContext { triplet_feel })
}

/// Estimates the time signature over the beat grid implied by a detection
/// result. Experimental: only the beats-per-bar grouping (2, 3, 4, 6)
/// is estimated, from beat-synchronous features, and the estimate is a
/// hint rather than ground truth (see the meter module docs). Returns
/// `None` when there's too little data to estimate. Pass the
/// [`DetectionContext`] returned by [`detect_with_onsets`] (or
/// `DetectionContext::default()` when calling with hand-built onsets).
pub fn estimate_meter(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    bpm: f64,
    offset: f64,
    context: &DetectionContext,
) -> Option<MeterEstimate> {
    meter::estimate_meter(
        onsets,
        samples,
        sample_rate,
        bpm,
        offset,
        context.triplet_feel,
    )
}

/// Detects tempo sections across the full audio clip, splitting variable-BPM
/// tracks into steady sections and unsteady/rubato bridges while collapsing
/// constant-BPM tracks into a single section.
pub fn detect_sections(
    samples: &[f32],
    sample_rate: u32,
    opts: &DetectOptions,
) -> Vec<TempoSection> {
    let onsets = onset::find_onsets(samples, sample_rate);
    if let Some(sections) = tcn::detect_sections_neural(samples, sample_rate, &onsets, opts) {
        return sections;
    }
    sections::detect_sections(&onsets, samples, sample_rate, opts)
}
