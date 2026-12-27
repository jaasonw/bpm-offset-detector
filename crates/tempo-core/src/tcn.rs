//! Pure-Rust depthwise-separable dilated 1D-TCN (`dw_96_9b`, ~196 KB folded
//! int8 weights) for neural beat & downbeat tracking.
//!
//! Computes a 50 Hz 40-band log-mel spectrogram at 22.05 kHz, runs the 2D-conv
//! front-end + 9 dilated depthwise-separable residual blocks (dilations
//! `1..=256`, receptive field ~40s), and decodes the beat/downbeat activation
//! curves into BPM, sub-millisecond beat offset, and optional downbeat meter.

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::meter::{estimate_meter, MeterEstimate};
use crate::offset::{calculate_offset, snap_offset_to_transient};
use crate::sections::TempoSection;
use crate::{DetectOptions, Onset, TempoResult};

const TCN_SR: u32 = 22050;
const N_FFT: usize = 1024;
const HOP: usize = 441; // exact 50 Hz (20ms)
const FPS: f64 = 50.0;
const N_MELS: usize = 40;
const CH: usize = 96;
const N_BLOCKS: usize = 9;
const DW_K: usize = 5;

/// Minimum clip duration (seconds) required before running the neural tracker.
/// Short synthetic click trains in unit tests fall back cleanly to DSP.
pub(crate) const MIN_NEURAL_SECS: f64 = 10.0;

static WEIGHTS_BIN: &[u8] = include_bytes!("tcn_weights.bin");

struct LayerWeights {
    scales: Vec<f32>,
    biases: Vec<f32>,
    /// Pre-dequantized weights (`out_ch * elem_per_out`) for fast SIMD f32 loops.
    weights: Vec<f32>,
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u32(&mut self) -> u32 {
        let b: [u8; 4] = self.data[self.pos..self.pos + 4].try_into().unwrap();
        self.pos += 4;
        u32::from_le_bytes(b)
    }

    fn read_f32_vec(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b: [u8; 4] = self.data[self.pos..self.pos + 4].try_into().unwrap();
            self.pos += 4;
            out.push(f32::from_le_bytes(b));
        }
        out
    }

    fn read_layer(&mut self, out_ch: usize, elem_per_out: usize) -> LayerWeights {
        let scales = self.read_f32_vec(out_ch);
        let biases = self.read_f32_vec(out_ch);
        let total = out_ch * elem_per_out;
        let qbytes = &self.data[self.pos..self.pos + total];
        self.pos += total;
        let mut weights = Vec::with_capacity(total);
        for (o, &s) in scales.iter().enumerate() {
            let base = o * elem_per_out;
            for &qb in &qbytes[base..base + elem_per_out] {
                weights.push((qb as i8) as f32 * s);
            }
        }
        LayerWeights {
            scales,
            biases,
            weights,
        }
    }
}

struct TcnModel {
    fe0: LayerWeights,                                       // (16, 1*3*3)
    fe1: LayerWeights,                                       // (24, 16*3*3)
    fe2: LayerWeights,                                       // (96, 24*1*2)
    blocks: Vec<(LayerWeights, LayerWeights, LayerWeights)>, // (dw, pw1, pw2)
    head: LayerWeights,                                      // (2, 96)
}

impl TcnModel {
    fn load() -> Self {
        let mut r = BinReader::new(WEIGHTS_BIN);
        assert_eq!(&r.data[0..4], b"TCN1", "invalid TCN weight header");
        r.pos = 4;
        let ch = r.read_u32() as usize;
        let n_blocks = r.read_u32() as usize;
        assert_eq!(ch, CH);
        assert_eq!(n_blocks, N_BLOCKS);

        let fe0 = r.read_layer(16, 9);
        let fe1 = r.read_layer(24, 16 * 9);
        let fe2 = r.read_layer(CH, 24 * 2);
        let mut blocks = Vec::with_capacity(N_BLOCKS);
        for _ in 0..N_BLOCKS {
            let dw = r.read_layer(CH, DW_K);
            let pw1 = r.read_layer(CH, CH);
            let pw2 = r.read_layer(CH, CH);
            blocks.push((dw, pw1, pw2));
        }
        let head = r.read_layer(2, CH);
        let _ = &head.scales;
        Self {
            fe0,
            fe1,
            fe2,
            blocks,
            head,
        }
    }
}

/// Output of the neural beat & downbeat tracker at 50 Hz (20ms/frame).
pub(crate) struct NeuralActivations {
    pub beat: Vec<f32>,
    #[cfg(test)]
    pub downbeat: Vec<f32>,
}

/// Resamples mono PCM to 22,050 Hz, computes the 40-band 50 Hz log-mel
/// spectrogram, and runs the `dw_96_9b` TCN to produce `(beat, downbeat)`
/// activation curves in `[0, 1]`.
pub(crate) fn run_neural_tracker(samples: &[f32], sample_rate: u32) -> Option<NeuralActivations> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let dur = samples.len() as f64 / sample_rate as f64;
    if dur < MIN_NEURAL_SECS {
        return None;
    }

    let pcm_22k = resample_to_22050(samples, sample_rate);
    let (mel, n_frames) = compute_logmel(&pcm_22k)?;
    let model = TcnModel::load();
    let (beat, _downbeat) = forward_tcn(&model, &mel, n_frames);
    Some(NeuralActivations {
        beat,
        #[cfg(test)]
        downbeat: _downbeat,
    })
}

fn resample_to_22050(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if sample_rate == TCN_SR {
        return samples.to_vec();
    }
    if sample_rate == TCN_SR * 2 {
        let out_len = samples.len() / 2;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            out.push(0.5 * (samples[2 * i] + samples[2 * i + 1]));
        }
        return out;
    }
    let ratio = sample_rate as f64 / TCN_SR as f64;
    let out_len = (samples.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos as usize;
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx];
        let b = samples.get(idx + 1).copied().unwrap_or(a);
        out.push(a + frac * (b - a));
    }
    out
}

fn compute_logmel(pcm: &[f32]) -> Option<(Vec<f32>, usize)> {
    if pcm.len() < N_FFT {
        return None;
    }
    let n_frames = 1 + (pcm.len() - N_FFT) / HOP;
    if n_frames < 100 {
        return None;
    }

    // HTK triangular mel filterbank (40 bands, 30 Hz..10,000 Hz), stored as
    // sparse (bin_start, weights) per band for fast inner loop.
    let n_bins = N_FFT / 2 + 1;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0_f64.powf(m / 2595.0) - 1.0);
    let m_lo = hz_to_mel(30.0);
    let m_hi = hz_to_mel(10000.0);
    let mut hz = [0.0f64; N_MELS + 2];
    for (i, h) in hz.iter_mut().enumerate() {
        let m = m_lo + (m_hi - m_lo) * (i as f64 / (N_MELS + 1) as f64);
        *h = mel_to_hz(m);
    }
    let mut fb_sparse: Vec<(usize, Vec<f32>)> = Vec::with_capacity(N_MELS);
    let bin_hz = TCN_SR as f64 / N_FFT as f64;
    for i in 0..N_MELS {
        let lo = hz[i];
        let mid = hz[i + 1];
        let hi = hz[i + 2];
        let mut start = n_bins;
        let mut weights = Vec::new();
        for k in 0..n_bins {
            let f = k as f64 * bin_hz;
            let up = (f - lo) / (mid - lo).max(1e-6);
            let dn = (hi - f) / (hi - mid).max(1e-6);
            let w = up.min(dn).max(0.0) as f32;
            if w > 0.0 {
                if start == n_bins {
                    start = k;
                }
                weights.push(w);
            } else if start != n_bins {
                break;
            }
        }
        fb_sparse.push((start, weights));
    }

    // Symmetric Hann window matching `np.hanning(1024)`.
    let mut hann = [0.0f32; N_FFT];
    for (i, h) in hann.iter_mut().enumerate() {
        *h = (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (N_FFT - 1) as f64).cos()) as f32;
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
    let mut mag = [0.0f32; N_FFT / 2 + 1];
    let mut mel = vec![0.0f32; n_frames * N_MELS];

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for t in 0..n_frames {
        let base = t * HOP;
        for i in 0..N_FFT {
            buf[i] = Complex32::new(pcm[base + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..n_bins {
            mag[k] = buf[k].norm();
        }
        let row = &mut mel[t * N_MELS..(t + 1) * N_MELS];
        for (m, (start, ws)) in fb_sparse.iter().enumerate() {
            let mut acc = 0.0f32;
            for (j, &w) in ws.iter().enumerate() {
                acc += mag[start + j] * w;
            }
            let v = (1.0 + 10.0 * acc).ln();
            row[m] = v;
            sum += v as f64;
            sum_sq += (v as f64) * (v as f64);
        }
    }

    let total = (n_frames * N_MELS) as f64;
    let mean = (sum / total) as f32;
    let var = (sum_sq / total - (sum / total) * (sum / total)).max(0.0);
    let inv_std = 1.0 / (var.sqrt() as f32 + 1e-5);
    for v in &mut mel {
        *v = (*v - mean) * inv_std;
    }

    Some((mel, n_frames))
}

#[inline]
fn elu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        x.exp() - 1.0
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn forward_tcn(model: &TcnModel, mel: &[f32], t_len: usize) -> (Vec<f32>, Vec<f32>) {
    // --- Front-end Conv2d(1->16, 3x3, pad=1) + ELU + MaxPool(1, 4) ---
    // Input mel: [T, 40] -> pooled c0: [T, 10, 16]
    let mut fe0_pool = vec![f32::NEG_INFINITY; t_len * 10 * 16];
    for t in 0..t_len {
        for f in 0..40 {
            let pf = f / 4;
            let dst_base = (t * 10 + pf) * 16;
            for o in 0..16 {
                let w = &model.fe0.weights[o * 9..(o + 1) * 9];
                let mut sum = model.fe0.biases[o];
                for kt in 0..3 {
                    let ti = t as isize + kt as isize - 1;
                    if ti < 0 || ti >= t_len as isize {
                        continue;
                    }
                    let row = &mel[ti as usize * 40..(ti as usize + 1) * 40];
                    for kf in 0..3 {
                        let fi = f as isize + kf as isize - 1;
                        if (0..40).contains(&fi) {
                            sum += w[kt * 3 + kf] * row[fi as usize];
                        }
                    }
                }
                let v = elu(sum);
                if v > fe0_pool[dst_base + o] {
                    fe0_pool[dst_base + o] = v;
                }
            }
        }
    }

    // --- Front-end Conv2d(16->24, 3x3, pad=1) + ELU + MaxPool(1, 5) ---
    // Input fe0_pool: [T, 10, 16] -> pooled fe1_pool: [T, 2, 24]
    let mut fe1_pool = vec![f32::NEG_INFINITY; t_len * 2 * 24];
    for t in 0..t_len {
        for f in 0..10 {
            let pf = f / 5;
            let dst_base = (t * 2 + pf) * 24;
            for o in 0..24 {
                let w_o = &model.fe1.weights[o * (16 * 9)..(o + 1) * (16 * 9)];
                let mut sum = model.fe1.biases[o];
                for kt in 0..3 {
                    let ti = t as isize + kt as isize - 1;
                    if ti < 0 || ti >= t_len as isize {
                        continue;
                    }
                    for kf in 0..3 {
                        let fi = f as isize + kf as isize - 1;
                        if !(0..10).contains(&fi) {
                            continue;
                        }
                        let src = &fe0_pool[(ti as usize * 10 + fi as usize) * 16..][..16];
                        let k_idx = kt * 3 + kf;
                        for ic in 0..16 {
                            sum += w_o[ic * 9 + k_idx] * src[ic];
                        }
                    }
                }
                let v = elu(sum);
                if v > fe1_pool[dst_base + o] {
                    fe1_pool[dst_base + o] = v;
                }
            }
        }
    }
    drop(fe0_pool);

    // --- Front-end Conv2d(24->96, 1x2) + ELU ---
    // Input fe1_pool: [T, 2, 24] -> x: [T, 96]
    let mut x = vec![0.0f32; t_len * CH];
    for t in 0..t_len {
        let s0 = &fe1_pool[(t * 2) * 24..][..24];
        let s1 = &fe1_pool[(t * 2 + 1) * 24..][..24];
        let dst = &mut x[t * CH..(t + 1) * CH];
        for (o, out) in dst.iter_mut().enumerate() {
            let w_o = &model.fe2.weights[o * 48..(o + 1) * 48];
            let mut sum = model.fe2.biases[o];
            for ic in 0..24 {
                sum += w_o[ic * 2] * s0[ic] + w_o[ic * 2 + 1] * s1[ic];
            }
            *out = elu(sum);
        }
    }
    drop(fe1_pool);

    // --- 9 Depthwise-Separable Dilated TCN Residual Blocks ---
    let mut tmp_dw = vec![0.0f32; t_len * CH];
    let mut tmp_pw = vec![0.0f32; t_len * CH];
    for (b_idx, (dw, pw1, pw2)) in model.blocks.iter().enumerate() {
        let dilation = 1isize << b_idx;
        let pad = 2 * dilation;

        // 1. Depthwise Conv1d (ch=96, k=5, dilation) + ELU
        // Rearrange dw weights [96, 5] -> [5, 96] for contiguous 96-wide SIMD.
        let mut dw_t = [[0.0f32; CH]; DW_K];
        for (k, wk) in dw_t.iter_mut().enumerate() {
            for (c, slot) in wk.iter_mut().enumerate() {
                *slot = dw.weights[c * DW_K + k];
            }
        }
        for t in 0..t_len {
            let dst = &mut tmp_dw[t * CH..(t + 1) * CH];
            dst.copy_from_slice(&dw.biases);
            for (k, wk) in dw_t.iter().enumerate() {
                let ti = t as isize + (k as isize) * dilation - pad;
                if ti >= 0 && ti < t_len as isize {
                    let src = &x[ti as usize * CH..(ti as usize + 1) * CH];
                    for c in 0..CH {
                        dst[c] += wk[c] * src[c];
                    }
                }
            }
            for v in dst.iter_mut() {
                *v = elu(*v);
            }
        }

        // 2. Pointwise Conv1d (96 -> 96) + ELU
        for t in 0..t_len {
            let src = &tmp_dw[t * CH..(t + 1) * CH];
            let dst = &mut tmp_pw[t * CH..(t + 1) * CH];
            for (o, out) in dst.iter_mut().enumerate() {
                let w_row = &pw1.weights[o * CH..(o + 1) * CH];
                let mut sum = pw1.biases[o];
                for c in 0..CH {
                    sum += w_row[c] * src[c];
                }
                *out = elu(sum);
            }
        }

        // 3. Pointwise Conv1d (96 -> 96) + ELU + residual add into x
        for t in 0..t_len {
            let src = &tmp_pw[t * CH..(t + 1) * CH];
            let dst = &mut x[t * CH..(t + 1) * CH];
            for (o, out) in dst.iter_mut().enumerate() {
                let w_row = &pw2.weights[o * CH..(o + 1) * CH];
                let mut sum = pw2.biases[o];
                for c in 0..CH {
                    sum += w_row[c] * src[c];
                }
                *out += elu(sum);
            }
        }
    }

    // --- Head Conv1d(96 -> 2, k=1) + Sigmoid ---
    let mut beat = Vec::with_capacity(t_len);
    let mut downbeat = Vec::with_capacity(t_len);
    let w0 = &model.head.weights[0..CH];
    let w1 = &model.head.weights[CH..2 * CH];
    let b0 = model.head.biases[0];
    let b1 = model.head.biases[1];
    for t in 0..t_len {
        let src = &x[t * CH..(t + 1) * CH];
        let mut s0 = b0;
        let mut s1 = b1;
        for c in 0..CH {
            s0 += w0[c] * src[c];
            s1 += w1[c] * src[c];
        }
        beat.push(sigmoid(s0));
        downbeat.push(sigmoid(s1));
    }

    (beat, downbeat)
}

/// Decodes a beat activation curve slice `[start_frame..end_frame)` into top-3
/// BPM/offset/fitness candidates using autocorrelation + weighted circular
/// phase coherence (exact Rust port of the validated periodicity decoder).
pub(crate) fn decode_bpm_offset(
    beat: &[f32],
    opts: &DetectOptions,
) -> Option<(Vec<TempoResult>, f64)> {
    let (times, weights) = pick_peaks(beat, 0.30, 9);
    if times.len() < 8 {
        return None;
    }

    // Mean-centered autocorrelation over lags corresponding to min_bpm..max_bpm.
    let n = beat.len();
    let mean = beat.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let centered: Vec<f64> = beat.iter().map(|&v| v as f64 - mean).collect();
    let e0: f64 = centered.iter().map(|&v| v * v).sum();
    if e0 <= 1e-9 {
        return None;
    }

    let min_lag = ((3000.0 / opts.max_bpm).floor() as usize).clamp(8, 120);
    let max_lag = ((3000.0 / opts.min_bpm).ceil() as usize).clamp(min_lag + 1, 150);
    let mut ac = vec![0.0f64; max_lag + 2];
    for lag in 1..=max_lag + 1 {
        if lag >= n {
            break;
        }
        let mut s = 0.0;
        for i in 0..n - lag {
            s += centered[i] * centered[i + lag];
        }
        ac[lag] = s / e0;
    }

    let mut best_lag = min_lag;
    let mut best_s = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let mut s = ac[lag];
        if lag >= min_lag * 2 && ac[lag / 2] >= 0.90 * ac[lag] {
            s -= 0.15;
        }
        if s > best_s {
            best_s = s;
            best_lag = lag;
        }
    }

    let delta = if best_lag > min_lag && best_lag < max_lag {
        let (a, b, c) = (ac[best_lag - 1], ac[best_lag], ac[best_lag + 1]);
        let denom = a - 2.0 * b + c;
        if denom.abs() > 1e-6 {
            (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let coarse_bpm = 3000.0 / (best_lag as f64 + delta);

    let mut valid_ibis: Vec<f64> = times
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&dt| dt >= 60.0 / opts.max_bpm && dt <= 60.0 / opts.min_bpm)
        .collect();
    let med_bpm = if valid_ibis.len() >= 6 {
        valid_ibis.sort_by(|a, b| a.total_cmp(b));
        Some(60.0 / valid_ibis[valid_ibis.len() / 2])
    } else {
        None
    };

    let mut cands = vec![coarse_bpm];
    if let Some(mb) = med_bpm {
        if (mb - coarse_bpm).abs() > 2.0 {
            cands.push(mb);
        }
    }

    let w_sum: f64 = weights.iter().sum();
    let mut best_bpm = coarse_bpm.clamp(opts.min_bpm, opts.max_bpm);
    let mut best_coh = -1.0f64;

    for &base in &cands {
        for step in -30..=30 {
            let cand = base + step as f64 * 0.05;
            if cand < opts.min_bpm || cand > opts.max_bpm {
                continue;
            }
            let mut coh = phase_coherence(&times, &weights, w_sum, cand).0;
            if let Some(mb) = med_bpm {
                if (cand / mb - 1.0).abs() < 0.03 {
                    coh += 0.03;
                }
            }
            if coh > best_coh {
                best_coh = coh;
                best_bpm = cand;
            }
        }
    }

    // Fine +/-0.15 BPM scan (0.01 step).
    let mut fine_best = best_bpm;
    let mut fine_coh = -1.0f64;
    for step in -15..=15 {
        let cand = best_bpm + step as f64 * 0.01;
        if cand < opts.min_bpm || cand > opts.max_bpm {
            continue;
        }
        let coh = phase_coherence(&times, &weights, w_sum, cand).0;
        if coh > fine_coh {
            fine_coh = coh;
            fine_best = cand;
        }
    }

    // Snap to nearest integer when within 0.07 BPM and coherence holds.
    let rbpm = fine_best.round();
    if (fine_best - rbpm).abs() <= 0.07 && rbpm >= opts.min_bpm && rbpm <= opts.max_bpm {
        let rcoh = phase_coherence(&times, &weights, w_sum, rbpm).0;
        if rcoh >= fine_coh * 0.99 {
            fine_best = rbpm;
        }
    }

    let (coh, offset) = phase_coherence(&times, &weights, w_sum, fine_best);
    let mut results = vec![TempoResult {
        bpm: fine_best,
        offset,
        fitness: coh * 100.0,
    }];

    // Rank octave (0.5x, 2x) and compound (2/3x) alternatives by their
    // continuous beat-curve autocorrelation so useful re-interpretations
    // (e.g. 120 BPM 12/8 under a 180 BPM 3/4 lock) appear in rows 2–3 without
    // ever disturbing rank #1.
    let mut alts: Vec<(f64, f64)> = Vec::new();
    for mult in [0.5, 2.0, 2.0 / 3.0] {
        let alt = fine_best * mult;
        if alt >= opts.min_bpm && alt <= opts.max_bpm {
            let lag = (3000.0 / alt).round() as usize;
            let ac_score = ac.get(lag).copied().unwrap_or(0.0).max(0.0);
            let (acoh, _) = phase_coherence(&times, &weights, w_sum, alt);
            alts.push((alt, ac_score.max(acoh * 0.5)));
        }
    }
    alts.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (alt, score) in alts.into_iter().take(2) {
        let (_, aoff) = phase_coherence(&times, &weights, w_sum, alt);
        results.push(TempoResult {
            bpm: alt,
            offset: aoff,
            fitness: score * 100.0,
        });
    }

    Some((results, coh))
}

fn pick_peaks(p: &[f32], thresh: f32, min_dist: usize) -> (Vec<f64>, Vec<f64>) {
    let mut peaks: Vec<usize> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    for i in 1..p.len().saturating_sub(1) {
        if p[i] >= thresh && p[i] >= p[i - 1] && p[i] > p[i + 1] {
            if peaks.last().is_none_or(|&prev| i - prev >= min_dist) {
                peaks.push(i);
                vals.push(p[i]);
            } else if p[i] > *vals.last().unwrap() {
                *peaks.last_mut().unwrap() = i;
                *vals.last_mut().unwrap() = p[i];
            }
        }
    }
    let mut times = Vec::with_capacity(peaks.len());
    let mut weights = Vec::with_capacity(peaks.len());
    for (&i, &v) in peaks.iter().zip(&vals) {
        let (a, b, c) = (p[i - 1] as f64, p[i] as f64, p[i + 1] as f64);
        let denom = a - 2.0 * b + c;
        let delta = if denom.abs() > 1e-6 {
            (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        times.push((i as f64 + delta) / FPS);
        weights.push(v as f64);
    }
    (times, weights)
}

fn phase_coherence(times: &[f64], weights: &[f64], w_sum: f64, bpm: f64) -> (f64, f64) {
    let iv = 60.0 / bpm;
    let mut c_sum = 0.0;
    let mut s_sum = 0.0;
    for (&t, &w) in times.iter().zip(weights) {
        let ang = std::f64::consts::TAU * (t / iv);
        c_sum += w * ang.cos();
        s_sum += w * ang.sin();
    }
    let coh = c_sum.hypot(s_sum) / w_sum.max(1e-9);
    let mean_ang = s_sum.atan2(c_sum);
    let offset = ((mean_ang / std::f64::consts::TAU) * iv).rem_euclid(iv);
    (coh, offset)
}

/// Runs the neural beat/downbeat tracker once across `samples`, segments
/// variable-BPM or rubato sections from rolling local beat-interval
/// consistency, decodes full-section BPM + sub-millisecond offset for each
/// steady section, and attaches the 96-dim meter MLP estimate.
///
/// Returns `None` when the track is too short or has insufficient neural beat
/// coherence (letting the caller fall back cleanly to DSP).
pub(crate) fn detect_sections_neural(
    samples: &[f32],
    sample_rate: u32,
    onsets: &[Onset],
    opts: &DetectOptions,
) -> Option<Vec<TempoSection>> {
    let acts = run_neural_tracker(samples, sample_rate)?;
    let total_secs = samples.len() as f64 / sample_rate as f64;
    let beat = &acts.beat;

    // 1. Sliding 14s windows (hop 6s) over neural beat peaks to find steady vs
    // unsteady / tempo-changing regions.
    let (all_times, _) = pick_peaks(beat, 0.30, 9);
    if all_times.len() < 8 {
        return None;
    }

    let mut windows: Vec<(f64, Option<f64>)> = Vec::new();
    let win_len = 14.0;
    let hop = 6.0;
    let mut st = 0.0;
    while st + win_len <= total_secs + 0.5 {
        let en = (st + win_len).min(total_secs);
        let mut w_ibis: Vec<f64> = all_times
            .windows(2)
            .filter(|w| w[0] >= st && w[0] < en)
            .map(|w| w[1] - w[0])
            .filter(|&dt| dt >= 60.0 / opts.max_bpm && dt <= 60.0 / opts.min_bpm)
            .collect();
        let bpm = if w_ibis.len() >= 6 {
            w_ibis.sort_by(|a, b| a.total_cmp(b));
            let med = w_ibis[w_ibis.len() / 2];
            let inliers = w_ibis
                .iter()
                .filter(|&&dt| (dt - med).abs() <= 0.08 * med)
                .count();
            if inliers * 100 >= w_ibis.len() * 65 {
                Some(60.0 / med)
            } else {
                None
            }
        } else {
            None
        };
        windows.push((0.5 * (st + en), bpm));
        st += hop;
    }

    if windows.len() < 3 {
        let (mut results, coh) = decode_bpm_offset(beat, opts)?;
        if coh < 0.35 {
            return None;
        }
        snap_results_to_transients(samples, sample_rate, 0.0, total_secs, &mut results);
        let meter = results.first().and_then(|top| {
            estimate_meter_aligned(onsets, samples, sample_rate, 0.0, total_secs, top.bpm)
        });
        return Some(vec![TempoSection {
            start: 0.0,
            end: total_secs,
            results,
            meter,
            steady: true,
        }]);
    }

    // 2. Despeckle isolated 1-window glitches.
    for i in 1..windows.len() - 1 {
        let prev = windows[i - 1].1;
        let next = windows[i + 1].1;
        if same_tempo_opt(prev, next) && !same_tempo_opt(windows[i].1, prev) {
            windows[i].1 = prev;
        }
    }

    // 3. Group consecutive windows with matching tempo (including 2x/0.5x).
    let mut runs: Vec<(usize, usize, Option<f64>)> = Vec::new();
    let mut r_start = 0usize;
    let mut r_bpm = windows[0].1;
    for (i, &(_, b)) in windows.iter().enumerate().skip(1) {
        if !same_tempo_opt(b, r_bpm) {
            runs.push((r_start, i - 1, r_bpm));
            r_start = i;
            r_bpm = b;
        }
    }
    runs.push((r_start, windows.len() - 1, r_bpm));

    if runs.len() == 1 && runs[0].2.is_some() {
        let (mut results, coh) = decode_bpm_offset(beat, opts)?;
        if coh < 0.35 {
            return None;
        }
        snap_results_to_transients(samples, sample_rate, 0.0, total_secs, &mut results);
        let meter = results.first().and_then(|top| {
            estimate_meter_aligned(onsets, samples, sample_rate, 0.0, total_secs, top.bpm)
        });
        return Some(vec![TempoSection {
            start: 0.0,
            end: total_secs,
            results,
            meter,
            steady: true,
        }]);
    }

    // 4. Convert runs to contiguous sections and decode each steady section.
    let mut sections: Vec<TempoSection> = Vec::with_capacity(runs.len());
    for (idx, &(ws, we, bpm_opt)) in runs.iter().enumerate() {
        let sec_start = if idx == 0 {
            0.0
        } else {
            0.5 * (windows[runs[idx - 1].1].0 + windows[ws].0)
        };
        let sec_end = if idx + 1 == runs.len() {
            total_secs
        } else {
            0.5 * (windows[we].0 + windows[runs[idx + 1].0].0)
        };
        if bpm_opt.is_none() || ws == we {
            sections.push(TempoSection {
                start: sec_start,
                end: sec_end,
                results: Vec::new(),
                meter: None,
                steady: false,
            });
        } else {
            sections.push(decode_neural_section(
                beat,
                onsets,
                samples,
                sample_rate,
                sec_start,
                sec_end,
                opts,
            ));
        }
    }

    // 5. Absorb brief leading/trailing unsteady edges (<= 18s) and merge
    // adjacent compatible sections or phase-locked breakdowns.
    loop {
        let mut changed = false;
        if sections.len() >= 2
            && !sections[0].steady
            && sections[1].steady
            && sections[0].end - sections[0].start <= 18.0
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
                && sections[last].end - sections[last].start <= 18.0
            {
                let new_end = sections[last].end;
                sections.pop();
                sections[last - 1].end = new_end;
                changed = true;
            }
        }
        let mut i = 1;
        while i + 1 < sections.len() {
            let dur = sections[i].end - sections[i].start;
            let merge_mid = sections[i - 1].steady
                && sections[i + 1].steady
                && ((dur <= 14.0 && sections_same_tempo(&sections[i - 1], &sections[i + 1]))
                    || (!sections[i].steady
                        && sections_phase_locked(&sections[i - 1], &sections[i + 1])));
            if merge_mid {
                let s0 = sections[i - 1].start;
                let s1 = sections[i + 1].end;
                let comb = decode_neural_section(beat, onsets, samples, sample_rate, s0, s1, opts);
                sections.splice(i - 1..=i + 1, [comb]);
                changed = true;
            } else {
                i += 1;
            }
        }
        let mut merged: Vec<TempoSection> = Vec::with_capacity(sections.len());
        for sec in sections {
            let should_merge = merged
                .last()
                .is_some_and(|prev| match (prev.steady, sec.steady) {
                    (false, false) => true,
                    (true, true) => sections_same_tempo(prev, &sec),
                    _ => false,
                });
            if should_merge {
                let prev = merged.pop().unwrap();
                if prev.steady {
                    merged.push(decode_neural_section(
                        beat,
                        onsets,
                        samples,
                        sample_rate,
                        prev.start,
                        sec.end,
                        opts,
                    ));
                } else {
                    merged.push(TempoSection {
                        start: prev.start,
                        end: sec.end,
                        results: Vec::new(),
                        meter: None,
                        steady: false,
                    });
                }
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

    // 6. Collapse single steady section to full song, decoding over the full
    // track if coherence stays strong.
    let steady_count = sections.iter().filter(|s| s.steady).count();
    if steady_count == 0 {
        return None;
    }
    if sections.len() > 1 && steady_count == 1 {
        let mut only = sections.into_iter().find(|s| s.steady).unwrap();
        only.start = 0.0;
        only.end = total_secs;
        return Some(vec![only]);
    }

    Some(sections)
}

fn decode_neural_section(
    beat: &[f32],
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    start: f64,
    end: f64,
    opts: &DetectOptions,
) -> TempoSection {
    let f0 = ((start * FPS) as usize).min(beat.len());
    let f1 = ((end * FPS) as usize).min(beat.len());
    let sub_beat = &beat[f0..f1];
    let Some((mut results, coh)) = decode_bpm_offset(sub_beat, opts) else {
        return TempoSection {
            start,
            end,
            results: Vec::new(),
            meter: None,
            steady: false,
        };
    };
    if coh < 0.30 {
        return TempoSection {
            start,
            end,
            results: Vec::new(),
            meter: None,
            steady: false,
        };
    }

    // Convert section-relative offsets into full-song beat phase [0, interval),
    // then snap locally onto the exact physical waveform transient.
    for r in &mut results {
        if r.bpm > 0.0 {
            let iv = 60.0 / r.bpm;
            r.offset = (start + r.offset).rem_euclid(iv);
        }
    }
    snap_results_to_transients(samples, sample_rate, start, end, &mut results);

    let meter = results
        .first()
        .and_then(|top| estimate_meter_aligned(onsets, samples, sample_rate, start, end, top.bpm));

    TempoSection {
        start,
        end,
        results,
        meter,
        steady: true,
    }
}

/// Snaps each candidate's full-song offset locally onto the physical waveform
/// transient over a 60s representative slice of `[start, end)`.
pub(crate) fn snap_results_to_transients(
    samples: &[f32],
    sample_rate: u32,
    start: f64,
    end: f64,
    results: &mut [TempoResult],
) {
    let dur = end - start;
    let eval_start = if dur > 90.0 {
        (start + dur * 0.2).min(end - 60.0)
    } else {
        start
    };
    let eval_end = end.min(eval_start + 60.0);
    let s0 = (eval_start * sample_rate as f64) as usize;
    let s1 = ((eval_end * sample_rate as f64) as usize).min(samples.len());
    let slice = &samples[s0..s1];
    for r in results.iter_mut() {
        if r.bpm > 0.0 {
            let iv = 60.0 / r.bpm;
            let rel_base = (r.offset - eval_start).rem_euclid(iv);
            let snapped_rel = snap_offset_to_transient(slice, sample_rate, r.bpm, rel_base);
            r.offset = (eval_start + snapped_rel).rem_euclid(iv);
        }
    }
}

/// Estimates time signature over a 60s window inside `[start, end)` using the
/// waveform-peak beat offset (matching the exact phase alignment the 96-dim
/// meter MLP was trained on) while preserving the TCN's sub-millisecond human
/// beat offset in `TempoResult`.
fn estimate_meter_aligned(
    onsets: &[Onset],
    samples: &[f32],
    sample_rate: u32,
    start: f64,
    end: f64,
    bpm: f64,
) -> Option<MeterEstimate> {
    let dur = end - start;
    let eval_start = if dur > 90.0 {
        (start + dur * 0.2).min(end - 60.0)
    } else {
        start
    };
    let eval_end = end.min(eval_start + 60.0);
    let s0 = (eval_start * sample_rate as f64) as usize;
    let s1 = ((eval_end * sample_rate as f64) as usize).min(samples.len());
    let slice = &samples[s0..s1];
    let sec_onsets: Vec<Onset> = onsets
        .iter()
        .filter(|o| o.pos >= s0 && o.pos < s1)
        .map(|o| Onset::new(o.pos - s0, o.strength))
        .collect();
    let mut probe = [TempoResult {
        bpm,
        offset: 0.0,
        fitness: 0.0,
    }];
    calculate_offset(slice, sample_rate, &mut probe);
    estimate_meter(&sec_onsets, slice, sample_rate, bpm, probe[0].offset, false)
}

fn same_tempo_opt(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_tempo(x, y),
        _ => false,
    }
}

fn same_tempo(a: f64, b: f64) -> bool {
    if a <= 0.0 || b <= 0.0 {
        return false;
    }
    let r = a / b;
    (r - 1.0).abs() <= 0.06 || (r - 2.0).abs() <= 0.12 || (r - 0.5).abs() <= 0.06
}

fn sections_same_tempo(a: &TempoSection, b: &TempoSection) -> bool {
    match (a.results.first(), b.results.first()) {
        (Some(ra), Some(rb)) => same_tempo(ra.bpm, rb.bpm),
        _ => false,
    }
}

fn sections_phase_locked(a: &TempoSection, b: &TempoSection) -> bool {
    let (Some(ra), Some(rb)) = (a.results.first(), b.results.first()) else {
        return false;
    };
    if !same_tempo(ra.bpm, rb.bpm) {
        return false;
    }
    let half_grid = 30.0 / ra.bpm.max(rb.bpm);
    let diff = (ra.offset.rem_euclid(half_grid) - rb.offset.rem_euclid(half_grid)).abs();
    diff.min((diff - half_grid).abs()) <= 0.035
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_tcn_matches_pytorch_parity_vector() {
        let n = (TCN_SR * 12) as usize;
        let mut pcm = vec![0.0f32; n];
        for k in 0..24 {
            let pos = (k as f64 * 0.5 * TCN_SR as f64) as usize;
            let amp = if k % 4 == 0 { 0.9f32 } else { 0.5f32 };
            let freq = if k % 4 == 0 { 120.0f32 } else { 300.0f32 };
            for s in 0..800 {
                if pos + s < n {
                    let env = amp * (-(s as f32) / 180.0).exp();
                    let osc = (std::f32::consts::TAU * freq * s as f32 / TCN_SR as f32).sin();
                    pcm[pos + s] += env * osc;
                }
            }
        }

        let (mel, n_frames) = compute_logmel(&pcm).expect("mel");
        assert_eq!(n_frames, 598);
        let expected_mel = [6.32517f32, 7.25338, 4.86504, 2.23264, 1.04761];
        for (i, &exp) in expected_mel.iter().enumerate() {
            let got = mel[100 * N_MELS + i];
            assert!(
                (got - exp).abs() < 1e-3,
                "mel[100,{i}] mismatch: got {got}, expected {exp}"
            );
        }

        let acts = run_neural_tracker(&pcm, TCN_SR).expect("acts");
        let expected_pb = [
            0.68033f32, 0.22805, 0.0876, 0.06177, 0.07738, 0.12719, 0.12746, 0.08669, 0.10104,
            0.07829,
        ];
        let expected_pd = [
            0.37259f32, 0.08766, 0.04673, 0.03582, 0.05663, 0.11711, 0.07114, 0.04435, 0.0726,
            0.0653,
        ];
        for i in 0..10 {
            assert!(
                (acts.beat[100 + i] - expected_pb[i]).abs() < 2e-3,
                "pb[{}] mismatch: got {}, expected {}",
                100 + i,
                acts.beat[100 + i],
                expected_pb[i]
            );
            assert!(
                (acts.downbeat[100 + i] - expected_pd[i]).abs() < 2e-3,
                "pd[{}] mismatch: got {}, expected {}",
                100 + i,
                acts.downbeat[100 + i],
                expected_pd[i]
            );
        }

        let (results, coh) = decode_bpm_offset(&acts.beat, &DetectOptions::default()).unwrap();
        assert!(
            (results[0].bpm - 120.0).abs() < 0.2,
            "got {}",
            results[0].bpm
        );
        assert!(coh > 0.7, "coh {coh}");
    }
}
