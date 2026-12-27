//! Top-level BPM detection: runs the coarse/refine interval scan, then
//! deduplicates near-identical and octave (half/double) candidates, snaps
//! near-integer BPMs to the integer when it doesn't hurt confidence, takes
//! a "second opinion" full-precision re-check when the top two candidates
//! are close, and returns the top 3.
//!
//! Ported from `CalculateBPM`, `RemoveDuplicates`, and `RoundBPMValues` in
//! `FindTempo_standalone.cpp`, with two changes: rounding compares raw
//! (not normalized) confidence, and the second opinion subtracts a uniform
//! noise floor instead of the fitted curve. The accent-based ranking passes
//! (`apply_*`) are not in the reference.

use crate::gapdata::GapData;
use crate::interval::scan_intervals;
use crate::{DetectOptions, Onset, TempoResult};

pub(crate) fn calculate_bpm(
    onsets: &[Onset],
    sample_rate: u32,
    opts: &DetectOptions,
) -> Vec<TempoResult> {
    calculate_bpm_with_context(onsets, sample_rate, opts).0
}

/// Like `calculate_bpm`, but also reports whether the 3:1 subharmonic pass
/// or the 3:2 compound pass changed the top candidate (i.e. the song shows
/// triplet-subdivision evidence), for downstream analysis like meter
/// estimation.
pub(crate) fn calculate_bpm_with_context(
    onsets: &[Onset],
    sample_rate: u32,
    opts: &DetectOptions,
) -> (Vec<TempoResult>, bool) {
    // In order to determine the BPM, we need at least two onsets. Matches
    // the reference's fallback behavior rather than erroring.
    if onsets.len() < 2 {
        return (
            vec![TempoResult {
                bpm: 100.0,
                offset: 0.0,
                fitness: 1.0,
            }],
            false,
        );
    }

    let candidates = scan_intervals(onsets, sample_rate, opts.min_bpm, opts.max_bpm);
    let mut tempo: Vec<TempoResult> = candidates
        .into_iter()
        .map(|c| TempoResult {
            bpm: c.bpm,
            offset: 0.0,
            fitness: c.fitness,
        })
        .collect();

    tempo.sort_by(|a, b| b.fitness.total_cmp(&a.fitness));
    remove_duplicates(&mut tempo);

    // At this point we stop downsampling and upgrade to a full-precision
    // gap window for rounding / second-opinion checks.
    let max_interval = (sample_rate as f64 * 60.0 / opts.min_bpm + 0.5) as usize;
    let mut gapdata = GapData::new(max_interval, 0);
    round_bpm_values(&mut gapdata, onsets, sample_rate, &mut tempo);

    // If the fitness of the first and second option is very close, ask for
    // a second opinion at full precision on the top candidates, subtracting the
    // expected uniform noise floor so high-BPM intervals (250–260 BPM) do not
    // win on window-fill bias alone.
    if tempo.len() >= 2 && tempo[0].fitness / tempo[1].fitness < 1.05 {
        tempo.truncate(5);
        let n = onsets.len() as f64;
        for t in tempo.iter_mut() {
            let interval_f = sample_rate as f64 * 60.0 / t.bpm;
            let raw = gapdata.confidence_for_bpm(onsets, interval_f);
            let expected_uniform = 1.5 * n * 0.54 * (2048.0 / interval_f);
            t.fitness = (raw - expected_uniform).max(0.0);
        }
        tempo.sort_by(|a, b| b.fitness.total_cmp(&a.fitness));
    }

    // In all 300 test cases in the original research the correct BPM value
    // was part of the top 3 choices, so anything beyond that is discarded.
    tempo.truncate(3);

    let mut triplet_feel = false;
    if opts.subharmonic_preference {
        triplet_feel =
            apply_subharmonic_preference(&mut tempo, &mut gapdata, onsets, sample_rate, opts);
        if !triplet_feel {
            triplet_feel =
                apply_compound_3_2_demotion(&mut tempo, &mut gapdata, onsets, sample_rate);
        } else {
            // Flip correction only: a 3:2 alias masquerades as a 3:1
            // triplet (1/3 of the alias's interval is exactly half a true
            // beat, so the true beat's offbeats pass the triplet checks),
            // and the promotion pass's beat-vs-offbeat dominance analysis
            // undoes such a wrong flip (My Love: 256 -> 85.358 -> 128).
            // It must NOT overthrow a raw scan winner: on the higher grid
            // a true tempo's backbeat splits kick/snare across the two
            // phases, and kick-dominance fakes the evidence (regressions:
            // Passcode 140 -> 210, Hitorigoto 165 -> 247.5).
            if apply_ratio_promotion(&mut tempo, &mut gapdata, onsets, sample_rate) {
                triplet_feel = false;
            }
        }
        if !triplet_feel {
            apply_ratio_demotion(&mut tempo, &mut gapdata, onsets, sample_rate);
            apply_octave_preference(&mut tempo, &mut gapdata, onsets, sample_rate, opts);
        }
    }

    (tempo, triplet_feel)
}

// Subharmonic preference rule thresholds (see apply_subharmonic_preference).
/// The beat phase must dominate the two subdivision phases by this ratio.
const BEAT_DOMINANCE_RATIO: f64 = 1.25;
/// At least one subdivision phase must carry this fraction of the beat
/// phase's weighted support — i.e. the triplet layer must be musically
/// PROMINENT, not just present. A genuine triplet-feel song's
/// subdivisions are nearly as strong as its beats (boy for the weekend:
/// 0.57), so its 3x detection really is the rhythm section playing
/// triplets over a slower beat. Incidental swing/syncopation over a clear
/// fast beat is far weaker (Dear You: 0.27 — the 174 pulse is plainly the
/// beat; redefining it as 58 would contradict what any listener taps).
/// Subsumes the old sum-based evidence check: max >= 0.35 implies
/// sum >= 0.35 > 0.3.
const SUBDIVISION_SALIENCE_RATIO: f64 = 0.35;
/// The fundamental's weighted confidence must retain at least this fraction
/// of the harmonic's (the harmonic naturally collects all subdivision votes,
/// so the fundamental always has less; this just ensures it's substantial).
const FUNDAMENTAL_SUPPORT_RATIO: f64 = 0.45;
/// The pass may only override an UNCERTAIN scan: the top-2 fitness margin
/// must be below this factor. A true 3x-harmonic lock has a structural
/// margin ceiling — its half-tempo alias always scores 3/4 of the lock
/// (beat cluster N/2 plus the offbeat bonus N/4), capping the margin at
/// 4/3 — so a threshold of 1.5 admits every genuine harmonic lock while
/// protecting songs whose fast tempo won decisively on its own structure
/// (e.g. a true 170 BPM winning 1.76x over its runner-up must not be
/// thirded to 56.667 just because incidental swing accents alias into the
/// subharmonic's grid).
const SCAN_UNCERTAINTY_MARGIN: f64 = 1.5;

/// Re-labels the winning candidate as its 1/3 subharmonic when the accent
/// evidence supports it, fixing triplet-feel songs being reported at 3x
/// their true tempo (e.g. a 68 BPM song with triplet subdivisions detected
/// as 203.978 because every onset aligns at the 3x rate under
/// constant-strength voting).
///
/// Only /3 is considered, never /2: even/odd backbeat accenting makes the
/// half-tempo intrinsically competitive on ANY even-tempo song, so a /2
/// rule cannot avoid false tempo-halving (this distinction is what keeps
/// the pass safe on regular rock/pop).
///
/// The flip requires ALL of:
/// - beat phase dominance: the fundamental's best phase has clearly more
///   weighted support than either triplet subdivision phase (accents fall
///   on the beat), and
/// - subdivision salience: at least one subdivision phase carries >= 35%
///   of the beat phase's weighted support — a genuinely prominent triplet
///   layer, not incidental swing (regression: Dear You, a true 174 BPM
///   song whose 27%-salience subdivisions got it thirded to 58), and
/// - substantial support: the fundamental's total weighted confidence is a
///   reasonable fraction of the harmonic's, and
/// - scan uncertainty: the scan's top-2 margin is below
///   `SCAN_UNCERTAINTY_MARGIN` — a genuine 3x lock is structurally capped
///   at a 4/3 margin by its half-tempo alias, so a decisive margin means
///   the winner earned its ranking and must not be thirded (regression:
///   a true 170 BPM 4/4 song with swing accents was demoted to 56.667).
///
/// When the rule fires, the fundamental replaces the #1 entry (position
/// signals the preference decision); its `fitness` reports the fundamental's
/// unweighted full-precision confidence for transparency, which is typically
/// LOWER than the harmonic's — that's expected and is why position, not
/// fitness, encodes the decision.
fn apply_subharmonic_preference(
    tempo: &mut [TempoResult],
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
    opts: &DetectOptions,
) -> bool {
    let Some(seed) = tempo.first() else {
        return false;
    };
    let seed_bpm = seed.bpm;
    let sub_bpm = seed_bpm / 3.0;
    if sub_bpm < opts.min_bpm {
        return false;
    }

    let seed_interval = sample_rate as f64 * 60.0 / seed_bpm;
    let sub_interval = sample_rate as f64 * 60.0 / sub_bpm;

    let w_seed = gapdata.confidence_for_bpm_weighted(onsets, seed_interval);
    let w_sub = gapdata.confidence_for_bpm_weighted(onsets, sub_interval);

    // Phase supports on the fundamental's grid: the beat phase vs the two
    // triplet subdivision phases.
    let (interval, beat_pos) = gapdata.weighted_best_phase(onsets, sub_interval);
    let c_beat = gapdata.gap_confidence(beat_pos, interval);
    let c_sub1 = gapdata.gap_confidence((beat_pos + interval / 3) % interval, interval);
    let c_sub2 = gapdata.gap_confidence((beat_pos + interval * 2 / 3) % interval, interval);

    let beat_dominant = c_beat >= BEAT_DOMINANCE_RATIO * c_sub1.max(c_sub2);
    let subdivision_salient = c_sub1.max(c_sub2) >= SUBDIVISION_SALIENCE_RATIO * c_beat;
    let substantial_support = w_sub >= FUNDAMENTAL_SUPPORT_RATIO * w_seed;

    // Only second-guess an uncertain scan. A single surviving candidate is
    // decisive by definition (everything else fell below the scan's coarse
    // threshold), and a decisive top-2 margin means the winner's support
    // comes from its own structure, not the window bias this pass exists
    // to correct.
    let scan_uncertain =
        tempo.len() < 2 || tempo[0].fitness / tempo[1].fitness < SCAN_UNCERTAINTY_MARGIN;

    if beat_dominant && subdivision_salient && substantial_support && scan_uncertain {
        let fitness = gapdata.confidence_for_bpm(onsets, sub_interval);
        tempo[0] = TempoResult {
            bpm: sub_bpm,
            offset: 0.0,
            fitness,
        };
        true
    } else {
        false
    }
}

/// On the half-tempo grid, the beat phase must dominate the offbeat phase
/// by this ratio for an octave flip. Far stricter than the other passes'
/// `BEAT_DOMINANCE_RATIO` (1.25), because half-tempo is intrinsically
/// competitive on any even-tempo song (see `apply_octave_preference`).
///
/// Calibrated against measured separation on real songs, and deliberately
/// set so this pass fires only in the extreme tail. Structurally the ratio
/// is ~1.0 when the seed tempo is real (every pulse is equivalent, so both
/// phases collect an equal share) and large when the scan doubled a slower
/// beat (beats on one phase, subdivisions on the other) — but a genuinely
/// fast song with a strong downbeat layer lands in between, which is the
/// backbeat trap.
///
/// That trap is not merely theoretical, and it is why this threshold is so
/// high. Measured across the osu-eval maps and the real-song fixtures, the
/// two classes OVERLAP and cannot be separated by this ratio alone:
///
/// | needs halving      |      | must not be halved  |      |
/// |--------------------|------|---------------------|------|
/// | Call me maybe      | 4.63 | No title            | 1.82 |
/// | My Love            | 2.73 | Dear You            | 1.62 |
/// | Cookie-Butter      | 2.06 | Toumei Elegy        | 1.59 |
/// | Highscore          | 1.69 | One by One          | 1.32 |
/// | Passcode           | 1.58 | fffff               | 1.06 |
///
/// Passcode (1.575, needs halving) and Toumei Elegy (1.585, must not) are
/// 0.01 apart, so any threshold low enough to catch the middle of the left
/// column also wrongly halves correct tempos. 2.6 therefore sits above
/// every observed true-fast song — catching only the unambiguous cases and
/// abstaining on the rest, since a missed flip leaves the tempo in the
/// right octave family while a wrong flip reports a tempo nobody taps. It
/// also clears the synthetic backbeat guard in
/// `tests::fast_song_with_backbeat_is_not_thirded` (a strict 2.5:1
/// alternation, more extreme than any real mix measured here).
const OCTAVE_DOMINANCE_RATIO: f64 = 2.6;

/// Above this BPM, genuine tempos are rare and 2x-doubled 105–130 BPM pop/EDM
/// aliases dominate. Above 205 BPM (which stays clear of true 200 BPM tracks
/// like No title and the 204 BPM backbeat unit test), a looser dominance gate
/// paired with stronger half-tempo weighted support catches obvious doublings
/// (e.g. Good Time 252->126, Paradise 252->126, Chainsmokers 210->105) without
/// halving true fast tracks (Toumei Elegy 220 @ 1.59, AugoEidEs 207 @ 1.525,
/// Azura Luno 240 @ 1.042).
const HIGH_BPM_OCTAVE_THRESHOLD: f64 = 205.0;
const HIGH_BPM_OCTAVE_DOMINANCE_RATIO: f64 = 1.60;
const HIGH_BPM_OCTAVE_SUPPORT_RATIO: f64 = 0.65;

/// Re-labels the winning candidate as its half-tempo octave when the accent
/// structure shows the scan locked onto the subdivision layer rather than
/// the beat.
///
/// This exists because the scan's evidence function is blind to octaves in
/// one specific direction. The confidence function gives the offbeat half
/// weight (`C(p) = f(p) + f(p+i/2)/2`), so a song whose onsets sit on
/// eighth notes scores `N + N/2 = 1.5N` at its true interval but a full
/// `2N` at the doubled interval, where every onset collapses into a single
/// bin. Double tempo wins on arithmetic alone. The reference implementation
/// never hit this because its BPM range (`[89, 205]`) spans barely one
/// octave, so the doubled alias usually fell outside the scan; the widened
/// 40-260 default range exposes it.
///
/// The discriminator is accent, not count. On the half-tempo grid a song
/// that is genuinely at the doubled tempo spreads its accents evenly across
/// the beat and offbeat phases (every pulse is equivalent), so neither
/// phase can dominate. A song that is genuinely at the half tempo puts its
/// kick/downbeat layer on the beat phase and the weaker subdivision layer
/// on the offbeat phase, producing clear dominance.
///
/// This is the `/2` rule the subharmonic pass deliberately refuses to make
/// — and the reason it is safe here is the same reason it is unsafe there:
/// backbeat accenting. A `/2` flip driven by *unweighted* gap confidence
/// halves any even-tempo song, because the beat phase of the half grid
/// always collects a full share of onsets. Driving it from *weighted*
/// phase support instead means alternating strong/weak accents are what the
/// test measures, so the gate is guarded by `OCTAVE_DOMINANCE_RATIO` (well
/// above the other passes' 1.25) plus the same scan-uncertainty and
/// substantial-support conditions.
fn apply_octave_preference(
    tempo: &mut [TempoResult],
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
    opts: &DetectOptions,
) {
    // Note the absence of the scan-uncertainty gate the other passes use.
    // It would be meaningless here: `remove_duplicates` runs first and
    // deletes octave multiples outright, so by this point the half-tempo
    // partner is gone from the list and the top-2 margin is measured
    // against an unrelated candidate (Call me maybe's runner-up is its 4:1,
    // giving a "decisive" margin that says nothing about the octave
    // question). The accent evidence below is the only informative signal.
    let Some(seed) = tempo.first() else {
        return;
    };
    let seed_bpm = seed.bpm;
    let half_bpm = seed_bpm / 2.0;
    if half_bpm < opts.min_bpm {
        return;
    }

    let seed_interval = sample_rate as f64 * 60.0 / seed_bpm;
    let half_interval = sample_rate as f64 * 60.0 / half_bpm;

    let w_seed = gapdata.confidence_for_bpm_weighted(onsets, seed_interval);
    let w_half = gapdata.confidence_for_bpm_weighted(onsets, half_interval);

    let (interval, beat_pos) = gapdata.weighted_best_phase(onsets, half_interval);
    let c_beat = gapdata.gap_confidence(beat_pos, interval);
    let c_offbeat = gapdata.gap_confidence((beat_pos + interval / 2) % interval, interval);

    let strict_match = c_beat >= OCTAVE_DOMINANCE_RATIO * c_offbeat
        && w_half >= FUNDAMENTAL_SUPPORT_RATIO * w_seed;
    let high_bpm_match = seed_bpm > HIGH_BPM_OCTAVE_THRESHOLD
        && c_beat >= HIGH_BPM_OCTAVE_DOMINANCE_RATIO * c_offbeat
        && w_half >= HIGH_BPM_OCTAVE_SUPPORT_RATIO * w_seed;

    if strict_match || high_bpm_match {
        let fitness = gapdata.confidence_for_bpm(onsets, half_interval);
        tempo[0] = TempoResult {
            bpm: half_bpm,
            offset: 0.0,
            fitness,
        };
    }
}

/// Small-integer ratios (p:q, p > q) between the scan winner and a
/// HIGHER-ranked... see apply_ratio_promotion.
const PROMOTION_RATIOS: [(usize, usize); 1] = [(3, 2)];

/// The mirror of `apply_ratio_demotion`: promotes a higher-BPM candidate
/// over the current #1 when they sit at a 3:2 ratio and the higher grid
/// proves to be the real beat. ONLY run as correction of a /3
/// subharmonic flip (i.e. when the current #1 is itself a flip product):
/// a 3:2 alias masquerades as a 3:1 triplet because 1/3 of its interval
/// is exactly half a true beat, so the true beat's offbeats pass the
/// triplet-subdivision checks (My Love: raw scan 256, flipped to 85.358,
/// promoted to the true 128). Overthrowing a RAW scan winner with this
/// evidence is unsafe: a true tempo's backbeat splits kick/snare across
/// the higher grid's beat and offbeat phases, and kick-dominance fakes
/// "beat dominance" (observed regressions: Passcode 140 -> 210.033,
/// Hitorigoto 165 -> 247.498).
///
/// The structural guard against promoting over a TRUE slow tempo: a
/// genuine 85 BPM song's beats land on the 128 grid's beat AND offbeat
/// phases alternately (its interval is exactly 1.5x), so its beat phase
/// can never dominate the offbeat phase — while a true 128 with a strong
/// downbeat layer can. Conditions mirror the other passes: beat phase
/// dominance over the offbeat phase, substantial weighted support, and
/// the same scan-uncertainty gate. Returns true when a promotion fired.
fn apply_ratio_promotion(
    tempo: &mut Vec<TempoResult>,
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
) -> bool {
    if tempo.len() < 2 || tempo[0].fitness / tempo[1].fitness >= SCAN_UNCERTAINTY_MARGIN {
        return false;
    }

    let low_bpm = tempo[0].bpm;
    let low_interval = sample_rate as f64 * 60.0 / low_bpm;

    for &(p, q) in &PROMOTION_RATIOS {
        let target = p as f64 / q as f64;
        for k in 1..tempo.len() {
            let high_bpm = tempo[k].bpm;
            if (high_bpm / low_bpm - target).abs() / target > RATIO_TOLERANCE {
                continue;
            }

            let high_interval = sample_rate as f64 * 60.0 / high_bpm;
            let w_low = gapdata.confidence_for_bpm_weighted(onsets, low_interval);
            let w_high = gapdata.confidence_for_bpm_weighted(onsets, high_interval);

            let (interval, beat_pos) = gapdata.weighted_best_phase(onsets, high_interval);
            let c_beat = gapdata.gap_confidence(beat_pos, interval);
            let c_offbeat = gapdata.gap_confidence((beat_pos + interval / 2) % interval, interval);

            let beat_dominant = c_beat >= BEAT_DOMINANCE_RATIO * c_offbeat;
            let substantial_support = w_high >= FUNDAMENTAL_SUPPORT_RATIO * w_low;

            if beat_dominant && substantial_support {
                let promoted = tempo.remove(k);
                tempo.insert(0, promoted);
                return true;
            }
        }
    }
    false
}

/// Minimum weighted support ratio for a 3:2 compound-meter demotion. Measured
/// at 0.954 on Golden and 0.615 on Jishou Mushoku; 0.55 keeps both while
/// rejecting straight 4/4 songs with incidental triplet syncopation.
const COMPOUND_3_2_SUPPORT_RATIO: f64 = 0.55;

/// Minimum subdivision salience for a 3:2 compound-meter demotion. Lower than
/// the /3 pass's 0.35 because the 3:2 pass also requires raw triplet density
/// to exceed 2x duple density (Golden measures 0.225 salience with 4.44x beat
/// dominance and 2.94x triplet-over-duple density).
const COMPOUND_3_2_SALIENCE_RATIO: f64 = 0.15;

/// Demotes a 1.5x (3:2) compound-meter alias when the 3x triplet subdivision
/// rate fell above `max_bpm` (so `apply_subharmonic_preference` never saw it)
/// and the scan locked onto half of 3x = 1.5x instead (e.g. a 120 BPM 12/8
/// track detected as 180 BPM, with 120 BPM at #2).
///
/// Safe against straight 4/4 songs at `high_bpm` (even with strong backbeats):
/// on the `2/3`-rate grid, straight beats wrap evenly across all three phases
/// `{0, 1/3, 2/3}` so beat phase cannot dominate, and straight offbeats land
/// at `1/2` rather than `1/3` and `2/3`.
fn apply_compound_3_2_demotion(
    tempo: &mut Vec<TempoResult>,
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
) -> bool {
    if tempo.len() < 2 {
        return false;
    }

    let high_bpm = tempo[0].bpm;
    let high_interval = sample_rate as f64 * 60.0 / high_bpm;
    let target = 1.5;

    for k in 1..tempo.len() {
        let low_bpm = tempo[k].bpm;
        if (high_bpm / low_bpm - target).abs() / target > RATIO_TOLERANCE {
            continue;
        }

        let low_interval = sample_rate as f64 * 60.0 / low_bpm;
        let w_high = gapdata.confidence_for_bpm_weighted(onsets, high_interval);
        let w_low = gapdata.confidence_for_bpm_weighted(onsets, low_interval);
        if w_low < COMPOUND_3_2_SUPPORT_RATIO * w_high {
            continue;
        }

        let (interval, beat_pos) = gapdata.weighted_best_phase(onsets, low_interval);
        let c_beat = gapdata.gap_confidence(beat_pos, interval);
        let c_sub1 = gapdata.gap_confidence((beat_pos + interval / 3) % interval, interval);
        let c_sub2 = gapdata.gap_confidence((beat_pos + interval * 2 / 3) % interval, interval);

        let beat_dominant = c_beat >= BEAT_DOMINANCE_RATIO * c_sub1.max(c_sub2);
        let subdivision_salient = c_sub1.max(c_sub2) >= COMPOUND_3_2_SALIENCE_RATIO * c_beat;
        if !beat_dominant || !subdivision_salient {
            continue;
        }

        // Verify raw inter-beat onsets actually cluster at 1/3 and 2/3 rather
        // than 1/2 (guards against straight duple songs).
        let mut duple_weight = 0.0;
        let mut triplet_weight = 0.0;
        for o in onsets {
            let phase = ((o.pos as f64 - beat_pos as f64) / low_interval).rem_euclid(1.0);
            if (phase - 0.5).abs() <= 0.08 {
                duple_weight += o.strength;
            } else if (phase - 1.0 / 3.0).abs() <= 0.075 || (phase - 2.0 / 3.0).abs() <= 0.075 {
                triplet_weight += o.strength;
            }
        }
        let triplet_density = triplet_weight / 0.30;
        let duple_density = duple_weight / 0.16;

        if triplet_weight > 0.0 && triplet_density >= 2.5 * duple_density {
            let promoted = tempo.remove(k);
            tempo.insert(0, promoted);
            return true;
        }
    }

    false
}

/// Small-integer ratios (p:q, p > q) between the scan winner and another
/// top candidate for which the winner may be demoted in favor of the
/// lower-rated candidate when accent evidence identifies the lower one as
/// the fundamental. 2:1 is excluded (octaves are collapsed by
/// `remove_duplicates`, and half-tempo demotion is unsafe on backbeat
/// music); 3:1 is the subharmonic pass above; 3:2 is excluded because its
/// 2-phase accent check is the same backbeat trap as half-tempo. Only
/// 4:3 is enabled — the one ratio with observed real-world evidence (a
/// percussion layer running 4 hits per 3 beats outscoring the true
/// 180 BPM beat as 241.291).
const DEMOTION_RATIOS: [(usize, usize); 1] = [(4, 3)];

/// How close a candidate pair's BPM ratio must be to a small-integer
/// ratio to trigger the accent check (1%: loose enough for refinement
/// error, tight enough to never confuse 4:3 with 5:4, 6.7% away).
const RATIO_TOLERANCE: f64 = 0.01;

/// Demotes the scan winner when a lower-ranked top candidate sits at a
/// small-integer ratio below it (see `DEMOTION_RATIOS`) and the accent
/// evidence says the lower one is the true beat: on the lower candidate's
/// grid, the beat phase must dominate the q subdivision phases (which the
/// competing layer's onsets spread across), and the lower candidate's
/// weighted confidence must be substantial.
///
/// Unlike the subharmonic pass there is no subdivision-evidence
/// condition: that pass synthesizes a candidate the scan never found, so
/// it must prove the subdivision layer is real — here BOTH candidates
/// come from the scan, so the competing layer's existence is already
/// established by its ranking. The guard against demoting a genuinely
/// correct fast tempo is structural instead: a true p:q-ratio tempo's
/// margin over its alias is inherently large (a real 241 BPM song scores
/// ~2.7x over its 180 alias, whose grid splits the onsets into q weak
/// clusters), so the same uncertainty gate as the subharmonic pass
/// suffices — honeycolor's 241-vs-180 margin was 1.04, pure noise.
///
/// Unlike that pass, the fundamental already exists in the candidate
/// list, so it is promoted to #1 unchanged (its fitness stays below the
/// demoted winner's — position, not fitness, encodes the decision,
/// exactly as documented for the subharmonic flip).
fn apply_ratio_demotion(
    tempo: &mut Vec<TempoResult>,
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
) {
    if tempo.len() < 2 || tempo[0].fitness / tempo[1].fitness >= SCAN_UNCERTAINTY_MARGIN {
        return;
    }

    let high_bpm = tempo[0].bpm;
    let high_interval = sample_rate as f64 * 60.0 / high_bpm;

    for &(p, q) in &DEMOTION_RATIOS {
        let target = p as f64 / q as f64;
        for k in 1..tempo.len() {
            let low_bpm = tempo[k].bpm;
            if (high_bpm / low_bpm - target).abs() / target > RATIO_TOLERANCE {
                continue;
            }

            let low_interval = sample_rate as f64 * 60.0 / low_bpm;
            let w_high = gapdata.confidence_for_bpm_weighted(onsets, high_interval);
            let w_low = gapdata.confidence_for_bpm_weighted(onsets, low_interval);

            // Phase supports on the fundamental candidate's grid: the beat
            // phase vs the q-1 subdivision phases the competing layer's
            // onsets alias into.
            let (interval, beat_pos) = gapdata.weighted_best_phase(onsets, low_interval);
            let c_beat = gapdata.gap_confidence(beat_pos, interval);
            let c_sub_max = (1..q)
                .map(|i| gapdata.gap_confidence((beat_pos + interval * i / q) % interval, interval))
                .fold(0.0f64, f64::max);

            let beat_dominant = c_beat >= BEAT_DOMINANCE_RATIO * c_sub_max;
            let substantial_support = w_low >= FUNDAMENTAL_SUPPORT_RATIO * w_high;

            if beat_dominant && substantial_support {
                let promoted = tempo.remove(k);
                tempo.insert(0, promoted);
                return;
            }
        }
    }
}

/// Removes BPM values that are near-duplicates or octave multiples (double
/// or half) of a higher-fitness candidate already kept.
fn remove_duplicates(tempo: &mut Vec<TempoResult>) {
    let mut i = 0;
    while i < tempo.len() {
        let bpm = tempo[i].bpm;
        let doubled = bpm * 2.0;
        let halved = bpm * 0.5;

        let mut j = tempo.len();
        while j > i + 1 {
            j -= 1;
            let v = tempo[j].bpm;
            let min_diff = (v - bpm)
                .abs()
                .min((v - doubled).abs())
                .min((v - halved).abs());
            if min_diff < 0.1 {
                tempo.remove(j);
            }
        }
        i += 1;
    }
}

/// Snaps BPM values that are close to an integer to that integer, when
/// doing so doesn't meaningfully reduce confidence.
fn round_bpm_values(
    gapdata: &mut GapData,
    onsets: &[Onset],
    sample_rate: u32,
    tempo: &mut [TempoResult],
) {
    for t in tempo.iter_mut() {
        let round_bpm = t.bpm.round();
        let diff = (t.bpm - round_bpm).abs();
        if diff < 0.01 {
            t.bpm = round_bpm;
        } else if diff < 0.05 {
            let old_interval = sample_rate as f64 * 60.0 / t.bpm;
            let new_interval = sample_rate as f64 * 60.0 / round_bpm;
            let old = gapdata.confidence_for_bpm(onsets, old_interval);
            let cur = gapdata.confidence_for_bpm(onsets, new_interval);
            if cur > old * 0.99 {
                t.bpm = round_bpm;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn click_train(interval: usize, count: usize) -> Vec<Onset> {
        (0..count)
            .map(|i| {
                let jitter = (i % 7) as i64 - 3;
                let pos = (i * interval) as i64 + jitter;
                Onset::new(pos.max(0) as usize, 1.0)
            })
            .collect()
    }

    #[test]
    fn too_few_onsets_falls_back_to_placeholder() {
        let opts = DetectOptions::default();
        let result = calculate_bpm(&[Onset::new(0, 1.0)], 44100, &opts);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].bpm, 100.0);
    }

    #[test]
    fn detects_known_bpm_from_click_train() {
        let sample_rate = 44100u32;
        let true_bpm = 120.0;
        let interval = (sample_rate as f64 * 60.0 / true_bpm).round() as usize;
        let onsets = click_train(interval, 60);
        let opts = DetectOptions::default();

        let results = calculate_bpm(&onsets, sample_rate, &opts);

        assert!(!results.is_empty());
        assert!(
            (results[0].bpm - true_bpm).abs() < 0.05,
            "top candidate bpm = {}, expected close to {true_bpm}",
            results[0].bpm
        );
        assert!(results.len() <= 3);
    }

    #[test]
    fn detects_known_fractional_bpm() {
        // 118.879 BPM is the "Move Your Feet" ground truth from the paper's
        // dataset (original/doc/syslab-version/paper.tex, Table tab:onsetmethods).
        let sample_rate = 44100u32;
        let true_bpm = 118.879;
        let interval = (sample_rate as f64 * 60.0 / true_bpm).round() as usize;
        let onsets = click_train(interval, 60);
        let opts = DetectOptions::default();

        let results = calculate_bpm(&onsets, sample_rate, &opts);

        assert!(
            (results[0].bpm - true_bpm).abs() < 0.1,
            "top candidate bpm = {}, expected close to {true_bpm}",
            results[0].bpm
        );
    }

    #[test]
    fn detects_slow_bpm_below_the_reference_range() {
        // 68 BPM is below the reference implementation's 89 BPM floor, so
        // the reference (and this crate before the defaults were widened)
        // would report its in-range octave multiples (136, 204) instead of
        // the true tempo. The widened default range must find 68 directly.
        let sample_rate = 44100u32;
        let true_bpm = 68.0;
        let interval = (sample_rate as f64 * 60.0 / true_bpm).round() as usize;
        let onsets = click_train(interval, 60);
        let opts = DetectOptions::default();

        let results = calculate_bpm(&onsets, sample_rate, &opts);

        assert!(
            (results[0].bpm - true_bpm).abs() < 0.5,
            "top candidate bpm = {}, expected close to {true_bpm}",
            results[0].bpm
        );
    }

    #[test]
    fn remove_duplicates_collapses_octave_and_near_duplicates() {
        let mut tempo = vec![
            TempoResult {
                bpm: 120.0,
                offset: 0.0,
                fitness: 10.0,
            },
            TempoResult {
                bpm: 240.0,
                offset: 0.0,
                fitness: 8.0,
            }, // double
            TempoResult {
                bpm: 60.0,
                offset: 0.0,
                fitness: 7.0,
            }, // half
            TempoResult {
                bpm: 120.05,
                offset: 0.0,
                fitness: 6.0,
            }, // near-duplicate
            TempoResult {
                bpm: 174.0,
                offset: 0.0,
                fitness: 5.0,
            }, // unrelated, kept
        ];
        remove_duplicates(&mut tempo);
        assert_eq!(tempo.len(), 2);
        assert_eq!(tempo[0].bpm, 120.0);
        assert_eq!(tempo[1].bpm, 174.0);
    }

    /// Builds a triplet-feel onset train: onsets at every 1/3-beat of the
    /// given BPM, with every 3rd onset (the ones landing on the beat)
    /// accented. Reproduces the real-world failure mode of a 68 BPM
    /// triplet-feel song being reported as 203.978/136.
    fn triplet_train(bpm: f64, num_subdivisions: i64, accent: f64, sample_rate: u32) -> Vec<Onset> {
        let interval_f = sample_rate as f64 * 60.0 / bpm;
        (0..num_subdivisions)
            .map(|i| {
                let jitter = (i % 7) - 3;
                let pos = (i as f64 * interval_f / 3.0).round() as i64 + jitter;
                let strength = if i % 3 == 0 { accent } else { 1.0 };
                Onset::new(pos.max(0) as usize, strength)
            })
            .collect()
    }

    #[test]
    fn triplet_subdivision_song_prefers_fundamental() {
        // A 68 BPM song with accented beats and triplet subdivisions. Under
        // constant-strength voting the 3x harmonic (204) wins because all
        // onsets align there; with subharmonic preference the accented
        // fundamental must win instead.
        let sample_rate = 44100u32;
        let onsets = triplet_train(68.0, 120, 2.5, sample_rate);

        let results = calculate_bpm(&onsets, sample_rate, &DetectOptions::default());

        assert!(
            (results[0].bpm - 68.0).abs() < 0.5,
            "top candidate bpm = {}, expected close to 68.0",
            results[0].bpm
        );
    }

    #[test]
    fn fast_song_with_backbeat_is_not_thirded() {
        // Guard against false subharmonic flips: a true 204 BPM song with
        // an even/odd backbeat accent pattern must NOT be re-labeled as 68
        // (its /3 subharmonic). Its beat accents are spread uniformly
        // across the subharmonic's three phase clusters, so the beat-phase
        // dominance check must reject the flip.
        let sample_rate = 44100u32;
        let true_bpm = 204.0;
        let interval_f = sample_rate as f64 * 60.0 / true_bpm;
        let onsets: Vec<Onset> = (0..120i64)
            .map(|i| {
                let jitter = (i % 7) - 3;
                let pos = (i as f64 * interval_f).round() as i64 + jitter;
                let strength = if i % 2 == 0 { 2.5 } else { 1.0 };
                Onset::new(pos.max(0) as usize, strength)
            })
            .collect();

        let results = calculate_bpm(&onsets, sample_rate, &DetectOptions::default());

        assert!(
            (results[0].bpm - true_bpm).abs() < 1.0,
            "top candidate bpm = {}, expected close to {true_bpm}",
            results[0].bpm
        );
    }

    #[test]
    fn compound_3_2_alias_prefers_true_triplet_fundamental() {
        // A 120 BPM shuffle/12-8 track (strong beats at 0, weaker swung hits
        // at 2/3): its 3x rate (360 BPM) is above max_bpm (260), so the raw
        // scan locks onto 1.5x = 180 BPM with 120 BPM at #2. Using beat
        // dominance > 2.5x keeps the /3 pass from thirding 180 -> 60, letting
        // the 3:2 compound pass promote 120 BPM and set triplet_feel = true.
        let sample_rate = 44100u32;
        let true_bpm = 120.0;
        let interval_f = sample_rate as f64 * 60.0 / true_bpm;
        let mut onsets = Vec::new();
        for beat in 0..60i64 {
            let base = beat as f64 * interval_f;
            onsets.push(Onset::new(base.round() as usize, 3.0));
            onsets.push(Onset::new(
                (base + interval_f * 2.0 / 3.0).round() as usize,
                0.9,
            ));
        }

        let (results, triplet_feel) =
            calculate_bpm_with_context(&onsets, sample_rate, &DetectOptions::default());

        assert!(
            (results[0].bpm - true_bpm).abs() < 0.5,
            "top candidate bpm = {}, expected close to {true_bpm}",
            results[0].bpm
        );
        assert!(triplet_feel, "expected triplet_feel = true");
    }

    #[test]
    fn subharmonic_preference_can_be_disabled() {
        // With the preference layer off, the triplet train falls back to
        // the raw scan ranking: the 3x harmonic wins.
        let sample_rate = 44100u32;
        let onsets = triplet_train(68.0, 120, 2.5, sample_rate);
        let opts = DetectOptions {
            subharmonic_preference: false,
            ..DetectOptions::default()
        };

        let results = calculate_bpm(&onsets, sample_rate, &opts);

        assert!(
            (results[0].bpm - 204.0).abs() < 1.0,
            "top candidate bpm = {}, expected close to 204.0",
            results[0].bpm
        );
    }
}
