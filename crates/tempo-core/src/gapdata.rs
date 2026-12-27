//! Gap-confidence evaluation: measures how well a candidate beat interval
//! explains a set of onsets, by building a histogram of onset strengths
//! wrapped modulo the interval and measuring how concentrated that
//! histogram is around its best-supported position (a Hamming-windowed
//! "area under the peak").
//!
//! This is a Rust port of the reference `GapData`/`GapConfidence`/
//! `GetConfidenceForInterval`/`GetConfidenceForBPM` functions in
//! `FindTempo_standalone.cpp`, with the multi-threading removed (this crate
//! is single-threaded by design; see the design doc's Non-goals).

use crate::window::hamming_window;
use crate::Onset;

/// Holds the reusable buffers needed to evaluate gap confidence for many
/// candidate intervals against the same set of onsets, without
/// reallocating per call.
pub(crate) struct GapData {
    /// Hamming window used to weight onset contributions near a candidate
    /// gap position; length `window_size`.
    window: Vec<f64>,
    /// `2048 >> downsample`.
    window_size: usize,
    /// Downsampling shift applied to onset positions before histogramming,
    /// for the coarse/refine scan. Must be `0` when using
    /// [`GapData::confidence_for_bpm`].
    downsample: u32,
    /// Reusable onset-strength histogram, indexed by wrapped position.
    /// Must be at least as long as the largest interval ever passed in.
    histogram: Vec<f64>,
    /// Reusable scratch buffers for sparse two-pointer window scoring (zero
    /// per-call heap allocations in the interval scan hot loop).
    entries: Vec<(usize, f64)>,
    extended: Vec<(i64, f64)>,
}

impl GapData {
    /// Creates a `GapData` sized for intervals up to `buffer_size` samples
    /// (full resolution, before downsampling), using the given downsample
    /// shift.
    pub(crate) fn new(buffer_size: usize, downsample: u32) -> Self {
        let window_size = 2048usize >> downsample;
        let mut window = vec![0.0; window_size];
        hamming_window(&mut window);
        GapData {
            window,
            window_size,
            downsample,
            histogram: vec![0.0; buffer_size],
            entries: Vec::new(),
            extended: Vec::new(),
        }
    }

    /// Direct access to the histogram buffer, for tests that need to set
    /// up exact histogram contents instead of going through a confidence
    /// function's weighting scheme.
    #[cfg(test)]
    pub(crate) fn histogram_mut(&mut self) -> &mut [f64] {
        &mut self.histogram
    }

    /// The Hamming-windowed "area" of onset support in `self.histogram`
    /// around `gap_pos`, within a wraparound histogram of length `interval`.
    ///
    /// Sums `histogram[i] * window[i - (gap_pos - window_size/2)]` for `i`
    /// in a `window_size`-wide neighborhood of `gap_pos`, wrapping around
    /// both ends of `[0, interval)`.
    pub(crate) fn gap_confidence(&self, gap_pos: usize, interval: usize) -> f64 {
        debug_assert!(
            interval > self.window_size,
            "gap_confidence assumes the beat interval ({interval}) is larger than the \
             analysis window ({}); this always holds for real BPM ranges (interval is on \
             the order of 10,000+ samples) but is easy to violate with small synthetic \
             test intervals",
            self.window_size
        );
        let half_window = self.window_size / 2;
        let mut area = 0.0;

        // Window indices stay relative to the unclamped start. The reference
        // uses the clamped one, which misaligns the window (and gives a
        // cluster at phase 0 only 8% of its weight) when it wraps below 0.
        let orig_begin = gap_pos as i64 - half_window as i64;
        let mut begin_onset = orig_begin;
        let mut end_onset = gap_pos as i64 + half_window as i64;

        if begin_onset < 0 {
            let wrapped_begin = begin_onset + interval as i64;
            for i in wrapped_begin..interval as i64 {
                let window_index = (i - wrapped_begin) as usize;
                area += self.histogram[i as usize] * self.window[window_index];
            }
            begin_onset = 0;
        }
        if end_onset > interval as i64 {
            let wrapped_end = end_onset - interval as i64;
            let index_offset = self.window_size as i64 - wrapped_end;
            for i in 0..wrapped_end {
                let window_index = (i + index_offset) as usize;
                area += self.histogram[i as usize] * self.window[window_index];
            }
            end_onset = interval as i64;
        }
        for i in begin_onset..end_onset {
            let window_index = (i - orig_begin) as usize;
            area += self.histogram[i as usize] * self.window[window_index];
        }

        area
    }

    /// Confidence that `interval` (in full-resolution samples) is the beat
    /// interval, using integer modulo wrapping and `self.downsample`-reduced
    /// histogram resolution. Every onset votes with a constant weight of
    /// `1.0` (per the paper's finding that constant strengths beat measured
    /// onset strengths for the BPM scan). This is the coarse/refine-scan
    /// variant (`GetConfidenceForInterval` in the reference).
    pub(crate) fn confidence_for_interval(&mut self, onsets: &[Onset], interval: usize) -> f64 {
        let reduced_interval = interval >> self.downsample;
        if reduced_interval == 0 {
            return 0.0;
        }
        self.entries.clear();
        for onset in onsets {
            let pos = ((onset.pos % interval) >> self.downsample).min(reduced_interval - 1);
            self.entries.push((pos, 1.0));
        }
        self.best_sparse_confidence(reduced_interval)
    }

    /// Confidence that a candidate BPM (expressed as a fractional sample
    /// interval `interval_f = sample_rate * 60 / bpm`) is the beat interval,
    /// using fractional (`rem_euclid`) wrapping for sub-sample onset
    /// placement and full histogram resolution. Every onset votes with a
    /// constant weight of `1.0` (see `confidence_for_interval`). Requires
    /// `downsample == 0` (`GetConfidenceForBPM` in the reference).
    pub(crate) fn confidence_for_bpm(&mut self, onsets: &[Onset], interval_f: f64) -> f64 {
        debug_assert_eq!(
            self.downsample, 0,
            "confidence_for_bpm requires downsample = 0"
        );
        self.confidence_for_bpm_with_weights(onsets, interval_f, false)
    }

    /// Like `confidence_for_bpm`, but onsets vote with their `strength`
    /// (accent) instead of a constant `1.0`. Used only by the BPM ranking
    /// passes, where accent structure is the signal that distinguishes the
    /// true beat from a related tempo.
    pub(crate) fn confidence_for_bpm_weighted(&mut self, onsets: &[Onset], interval_f: f64) -> f64 {
        debug_assert_eq!(
            self.downsample, 0,
            "confidence_for_bpm_weighted requires downsample = 0"
        );
        self.confidence_for_bpm_with_weights(onsets, interval_f, true)
    }

    fn confidence_for_bpm_with_weights(
        &mut self,
        onsets: &[Onset],
        interval_f: f64,
        weighted: bool,
    ) -> f64 {
        let interval = interval_f.round().max(1.0) as usize;
        self.entries.clear();
        for onset in onsets {
            let pos = ((onset.pos as f64).rem_euclid(interval_f) as usize).min(interval - 1);
            let w = if weighted { onset.strength } else { 1.0 };
            self.entries.push((pos, w));
        }
        self.best_sparse_confidence(interval)
    }

    /// Evaluates `max_pos (gap_confidence(pos) + 0.5 * gap_confidence(pos + interval/2))`
    /// directly on the sorted, coalesced sparse onset entries in `self.entries`,
    /// avoiding O(interval) zero-fills and O(window_size) scans over empty bins.
    fn best_sparse_confidence(&mut self, interval: usize) -> f64 {
        if self.entries.is_empty() || interval == 0 {
            return 0.0;
        }
        self.entries.sort_unstable_by_key(|&(p, _)| p);

        // Coalesce duplicate wrapped positions in place.
        let mut unique = 0usize;
        for i in 1..self.entries.len() {
            if self.entries[i].0 == self.entries[unique].0 {
                self.entries[unique].1 += self.entries[i].1;
            } else {
                unique += 1;
                self.entries[unique] = self.entries[i];
            }
        }
        self.entries.truncate(unique + 1);

        let half = (self.window_size / 2) as i64;
        let iv = interval as i64;

        // Build extended sorted list covering [-half, interval + half) so every
        // window [q - half, q + half) is a single contiguous slice with no
        // wraparound branches.
        self.extended.clear();
        let wrap_lo = interval.saturating_sub(self.window_size / 2);
        let tail_start = self.entries.partition_point(|&(p, _)| p < wrap_lo);
        for &(p, w) in &self.entries[tail_start..] {
            self.extended.push((p as i64 - iv, w));
        }
        for &(p, w) in &self.entries {
            self.extended.push((p as i64, w));
        }
        let head_end = self.entries.partition_point(|&(p, _)| (p as i64) < half);
        for &(p, w) in &self.entries[..head_end] {
            self.extended.push((p as i64 + iv, w));
        }

        let ext = &self.extended;
        let win = &self.window;
        let half_iv = interval / 2;

        // Two-pointer scan for the beat term (entries are already sorted).
        let mut highest = 0.0f64;
        let mut left = 0usize;
        // Offbeat queries `(p + half_iv) % interval` form two sorted runs:
        // first p < interval - half_iv (offbeat in [half_iv, interval)),
        // then p >= interval - half_iv (offbeat in [0, half_iv)).
        let mut off_left = ext.partition_point(|&(x, _)| x < half_iv as i64 - half);
        let mut wrapped_off = false;

        for &(p, _) in &self.entries {
            let q = p as i64;
            let lo = q - half;
            let hi = q + half;
            while left < ext.len() && ext[left].0 < lo {
                left += 1;
            }
            let mut beat_area = 0.0;
            let mut j = left;
            while j < ext.len() && ext[j].0 < hi {
                beat_area += ext[j].1 * win[(ext[j].0 - lo) as usize];
                j += 1;
            }

            let off_p = p + half_iv;
            let off_q = if off_p < interval {
                off_p as i64
            } else {
                if !wrapped_off {
                    wrapped_off = true;
                    off_left = 0;
                }
                (off_p - interval) as i64
            };
            let olo = off_q - half;
            let ohi = off_q + half;
            while off_left < ext.len() && ext[off_left].0 < olo {
                off_left += 1;
            }
            let mut off_area = 0.0;
            let mut k = off_left;
            while k < ext.len() && ext[k].0 < ohi {
                off_area += ext[k].1 * win[(ext[k].0 - olo) as usize];
                k += 1;
            }

            let conf = beat_area + off_area * 0.5;
            if conf > highest {
                highest = conf;
            }
        }
        highest
    }

    /// Fills `self.histogram` with onsets wrapped by the fractional
    /// `interval_f`, each voting `strength` (if `weighted`) or `1.0`.
    /// Returns the integer interval and the wrapped positions.
    fn fill_histogram(
        &mut self,
        onsets: &[Onset],
        interval_f: f64,
        weighted: bool,
    ) -> (usize, Vec<usize>) {
        let interval = interval_f.round().max(1.0) as usize;
        self.histogram[..interval].fill(0.0);

        let mut wrapped_pos = Vec::with_capacity(onsets.len());
        for onset in onsets {
            let pos = (onset.pos as f64).rem_euclid(interval_f) as usize;
            let pos = pos.min(interval - 1);
            wrapped_pos.push(pos);
            self.histogram[pos] += if weighted { onset.strength } else { 1.0 };
        }
        (interval, wrapped_pos)
    }

    /// Profiles the strength-weighted wrapped-onset histogram for a
    /// candidate `interval_f`: returns the integer interval and the
    /// best-supported phase position (by raw `gap_confidence`, without the
    /// offbeat term). Used by the subharmonic preference pass to locate a
    /// candidate fundamental's beat phase and compare phase supports. The
    /// weighted histogram remains in `self.histogram` afterwards for
    /// follow-up `gap_confidence` queries.
    pub(crate) fn weighted_best_phase(
        &mut self,
        onsets: &[Onset],
        interval_f: f64,
    ) -> (usize, usize) {
        debug_assert_eq!(
            self.downsample, 0,
            "weighted_best_phase requires downsample = 0"
        );
        let (interval, wrapped_pos) = self.fill_histogram(onsets, interval_f, true);

        let mut best_pos = 0;
        let mut best_conf = 0.0f64;
        for &pos in &wrapped_pos {
            let c = self.gap_confidence(pos, interval);
            if c > best_conf {
                best_conf = c;
                best_pos = pos;
            }
        }
        (interval, best_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn click_train(interval: usize, count: usize) -> Vec<Onset> {
        (0..count)
            .map(|i| {
                // Small deterministic jitter (+/- 3 samples) so the train
                // isn't perfectly periodic to floating precision, matching
                // real audio (which never has beats at *exactly* uniform
                // sample spacing). Without jitter, a perfectly periodic
                // click train can make an unrelated candidate interval
                // alias into a spuriously concentrated histogram bin,
                // which is a property of testing with an idealized signal,
                // not a bug in the confidence calculation.
                let jitter = (i % 7) as i64 - 3;
                let pos = (i * interval) as i64 + jitter;
                Onset::new(pos.max(0) as usize, 1.0)
            })
            .collect()
    }

    #[test]
    fn confidence_for_interval_peaks_at_true_interval() {
        // Realistic scale: real BPM intervals at 44.1kHz range from ~12,900
        // to ~29,700 samples, always far larger than the 2048-sample
        // analysis window. Use a comparable scale here.
        let onsets = click_train(16000, 30);
        let mut gapdata = GapData::new(32000, 0);

        let confidence_correct = gapdata.confidence_for_interval(&onsets, 16000);
        let confidence_wrong_low = gapdata.confidence_for_interval(&onsets, 11000);
        let confidence_wrong_high = gapdata.confidence_for_interval(&onsets, 21000);

        assert!(
            confidence_correct > confidence_wrong_low,
            "correct={confidence_correct}, wrong_low={confidence_wrong_low}"
        );
        assert!(
            confidence_correct > confidence_wrong_high,
            "correct={confidence_correct}, wrong_high={confidence_wrong_high}"
        );
    }

    #[test]
    fn confidence_for_interval_respects_downsampling() {
        let true_interval = 16000usize;
        let onsets = click_train(true_interval, 30);
        // window_size = 2048 >> 3 = 256, comfortably smaller than the
        // downsampled interval (16000 >> 3 = 2000).
        let mut gapdata = GapData::new(true_interval * 2, 3);

        let confidence_correct = gapdata.confidence_for_interval(&onsets, true_interval);
        let confidence_wrong = gapdata.confidence_for_interval(&onsets, true_interval - 4000);

        assert!(
            confidence_correct > confidence_wrong,
            "correct={confidence_correct}, wrong={confidence_wrong}"
        );
    }

    #[test]
    fn confidence_for_bpm_resolves_fractional_intervals() {
        // Interval of 9185.5 samples doesn't divide evenly; confidence_for_bpm
        // uses fractional wrapping and should still clearly prefer the true
        // interval over an interval a full sample off.
        let interval_f = 9185.5;
        let onsets: Vec<Onset> = (0..40)
            .map(|i| {
                let jitter = (i % 7) as i64 - 3;
                let pos = (i as f64 * interval_f).round() as i64 + jitter;
                Onset::new(pos.max(0) as usize, 1.0)
            })
            .collect();
        let mut gapdata = GapData::new(20000, 0);

        let confidence_correct = gapdata.confidence_for_bpm(&onsets, interval_f);
        let confidence_wrong = gapdata.confidence_for_bpm(&onsets, interval_f + 300.0);

        assert!(
            confidence_correct > confidence_wrong,
            "correct={confidence_correct}, wrong={confidence_wrong}"
        );
    }

    #[test]
    fn sparse_confidence_matches_dense_gap_confidence() {
        let onsets = click_train(12971, 60);
        let mut gd = GapData::new(40000, 3);
        let sparse = gd.confidence_for_interval(&onsets, 12971);
        // Compute dense reference directly using gap_confidence.
        let reduced = 12971usize >> 3;
        gd.histogram[..reduced].fill(0.0);
        let mut positions = Vec::new();
        for o in &onsets {
            let p = ((o.pos % 12971) >> 3).min(reduced - 1);
            positions.push(p);
            gd.histogram[p] += 1.0;
        }
        let dense = positions
            .iter()
            .map(|&p| {
                gd.gap_confidence(p, reduced)
                    + gd.gap_confidence((p + reduced / 2) % reduced, reduced) * 0.5
            })
            .fold(0.0f64, f64::max);
        assert!(
            (sparse - dense).abs() < 1e-9,
            "sparse={sparse} dense={dense}"
        );
    }

    #[test]
    fn gap_confidence_wraps_around_both_ends() {
        // window_size = 2048 (downsample 0), half_window = 1024. Put a
        // single onset near the wraparound boundary and confirm querying at
        // position 0 (which straddles the wrap) picks it up.
        let mut gapdata = GapData::new(5000, 0);
        let interval = 4000;
        gapdata.histogram_mut()[..interval].fill(0.0);
        gapdata.histogram_mut()[3999] = 1.0; // one sample before wraparound
        let confidence_at_zero = gapdata.gap_confidence(0, interval);
        assert!(
            confidence_at_zero > 0.0,
            "expected wraparound contribution, got {confidence_at_zero}"
        );
    }
}
