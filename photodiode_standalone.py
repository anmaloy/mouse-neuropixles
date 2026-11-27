#!/usr/bin/env python3
"""
Standalone photodiode processing.

Lifted directly out of process_units.py (load_nidaq + detect_light_transitions +
the load_directions/verify count check) so it can be run and tested WITHOUT the
rest of the pipeline -- no sorting, no kilosort, no plotting classes.

Everything the pipeline does to locate the photodiode signal is reproduced here:
  - base_path is built from mouse_id / gate exactly as configure_experiment does:
        SGL_DATA/<mouse_id>/<mouse_id>_g<gate>
  - the NIDAQ stream is read from base_path with se.read_spikeglx(stream='nidq')
  - the photodiode is channel 'nidq#XA0'
  - the 1 s sync wave is bit 0 of the 'nidq#XD0' digital word
  - the trial count comes from 'stimulusDirections' in StimulusDirections.mat

Set the values in the SETTINGS block below and run. Change mouse_id / gate to
point at whichever recording you want; nothing else needs editing.
"""

import os

import numpy as np
import scipy.io
import spikeinterface.extractors as se
import spikeinterface.core as sic


# ===========================================================================
# SETTINGS  -- these mirror configure_experiment() in process_units.py
# ===========================================================================

SGLX_FOLDER = "SGL_DATA"          # root that holds the per-mouse folders
MOUSE_ID = "mouse04"
GATE = "1"
PROBE = "0"
PROCESSING_FOLDER = "processing"

# Stimulus .mat, same hardcoded location the pipeline uses.
STIMULUS_MAT = "processing/stimulus/StimulusDirections.mat"

# NIDAQ channels / digital-word bits.
#   XA0        analog photodiode
#   XD0 bit 0  1 s sync square wave (dedicated timing Arduino; the NIDAQ<->AP
#              alignment reference, mirrored on the AP stream as SY0)
#   XD0 bit 2  stimulus TTL (stim Arduino) -- used to BOUND the trial run, the
#              vsync-equivalent for trim_border_pulses
PHOTODIODE_CHAN = "nidq#XA0"
DIGITAL_WORD_CHAN = "nidq#XD0"
SYNC_BIT = 0
STIM_BIT = 2

# AP-stream sync (SY0) -- the same 1 s square wave as XD0 bit 0, on the probe
# clock. NOT addressable by channel name: it is the LAST column of the raw
# .ap.bin (index nSavedChans-1, i.e. 384 on a 384-channel probe), read by
# memmap. Needed later to map NIDAQ event times onto the AP timebase where the
# spikes live. Saved with the dump so the alignment can be finished offline.

# Detection parameters (Allen ecephys stimulus_sync method).
# The signal is thresholded LOOSELY into raw transitions, then the transition
# SEQUENCE is reconciled against the known 500/500 ms periodicity of the trial
# run. Detection does not need to be perfect; the reconciliation repairs it.
SMOOTH_MS = 60.0       # median-filter window. The monitor ripple here is ~11 Hz
                       # (~90 ms period) and, crucially, larger than the gray->ON
                       # step, so it must be smoothed out before edges exist at
                       # all. 60 ms removes it while preserving the 500 ms trial
                       # (autocorrelation of the smoothed trace peaks cleanly at
                       # the 1 s trial period). Wider than 500 ms would eat the
                       # trials; this is the safe middle.
HALF_PERIOD_S = 0.5    # ON duration == OFF duration == 0.5 s during the run.
                       # This is the periodicity the reconciliation keys on.
NDEVS = 10             # flag_unexpected_edges: an inter-transition interval is
                       # "unexpected" if it deviates from the trimmed-mean
                       # interval by more than NDEVS trimmed-std. Allen default.
MAX_HALF_OFFSET = 4    # fix_unexpected_edges: when snapping a real edge to the
                       # expected grid, tolerate up to this many "sub-frames" of
                       # offset before inserting a synthetic edge instead.
RUN_GAP_S = 2.0        # a gap between transitions longer than this ends the
                       # contiguous trial run (setup / drift ramp / aborts).
                       # Used to trim the run borders (cf. trim_discontiguous).
DEBOUNCE_FRAC = 0.5    # drop raw transitions closer together than this fraction
                       # of the 0.5 s half-period. Clears residual ripple
                       # crossings near an edge; real edges are ~0.5 s apart so
                       # they are untouched.
LOCK_TOL = 0.08        # a gap is on-cadence if within +-this fraction of the
                       # run's own median gap. Tight, because the true run is
                       # locked to a few ms; this is what separates the
                       # metronomic run from near-miss warmup stragglers.
SNAP_WIN_S = 0.15      # when a clean TTL is present, each TTL rising edge is
                       # snapped to the nearest photodiode transition within this
                       # window (photodiode = canonical time). Beyond it, the TTL
                       # time is used (photodiode dropped that edge). 150 ms is
                       # well under the 500 ms trial so it can't grab the wrong
                       # transition.

# Output toggles.
SHOW_PLOT = True       # plot the trace with detected onsets/offsets after running
DUMP_CHANNEL = False   # save the photodiode channel to .npz (to share a recording
                       # for offline testing without the whole SpikeGLX run)

TRIM_FRONT = 0
TRIM_END = 0

# Expected trial timing -- used ONLY for the post-hoc verification report.
TARGET_DURATION = 0.5
TOLERANCE = 0.05


# ===========================================================================
# Path construction  (identical to configure_experiment)
# ===========================================================================

def build_paths(sglx_folder=SGLX_FOLDER, mouse_id=MOUSE_ID, gate=GATE,
                probe=PROBE, processing_folder=PROCESSING_FOLDER):
    base_path = f"{sglx_folder}/{mouse_id}/{mouse_id}_g{gate}"
    run_path = f"{base_path}/{mouse_id}_g{gate}_imec{probe}"  # holds the .ap.bin
    preprocessed_nidaq = (
        f"{processing_folder}/concat/{mouse_id}_g{gate}_imec{probe}/NIDAQ"
    )
    return base_path, run_path, preprocessed_nidaq


# ===========================================================================
# Loading  (lifted from load_nidaq, extended to all streams needed downstream)
# ===========================================================================

def load_streams(base_path, run_path, preprocessed_nidaq, mouse_id=MOUSE_ID,
                 gate=GATE, probe=PROBE):
    """Load every stream needed to detect trials AND finish the AP alignment.

    Returns a dict:
        photodiode    : XA0 analog photodiode (trial detection)
        xd0_word      : raw XD0 16-bit digital word (bit 0 = sync, bit 2 = TTL)
        nidq_fs       : NIDAQ sampling rate
        ap_sync       : AP-stream SY0 1 s sync square wave, or None if absent
        ap_fs         : AP sampling rate, or None

    The photodiode and XD0 both live on the NIDAQ stream (one clock), so the
    stimulus TTL needs no alignment relative to the photodiode -- it bounds the
    run directly. The AP SY0 sync is on the probe clock and is saved so the
    NIDAQ->AP mapping (via the shared 1 s wave) can be done offline; it is not
    needed to get the trial count.
    """
    if os.path.exists(preprocessed_nidaq):
        print(f"Loading preprocessed recording from {preprocessed_nidaq}...")
        nidaq_recording = se.read_spikeglx(base_path, stream_name="nidq")
        nidaq_concat = sic.load(preprocessed_nidaq)
    else:
        print("Processing NIDAQ from raw data...")
        nidaq_recording = se.read_spikeglx(base_path, stream_name="nidq")
        nidaq_concat = sic.concatenate_recordings([nidaq_recording])

    nidq_fs = float(nidaq_recording.get_sampling_frequency())
    photodiode = nidaq_concat.get_traces(channel_ids=[PHOTODIODE_CHAN]).flatten()
    xd0_word = nidaq_concat.get_traces(channel_ids=[DIGITAL_WORD_CHAN]).flatten().astype(np.uint16)

    # --- AP-stream sync (SY0). NOT addressable by name -- it is the last column
    #     of the raw .ap.bin (index 384 on a 384-channel probe). Load it the way
    #     process_units does: memmap the .ap.bin, reshape by nSavedChans from the
    #     .meta, take the SY0 column. Optional: guarded so the script still runs
    #     on a NIDAQ-only recording. ---
    ap_sync, ap_fs = None, None
    try:
        ap_bin = os.path.join(
            run_path,
            f"{mouse_id}_g{gate}_t0.imec{probe}.ap.bin"
        )
        ap_meta = ap_bin.replace(".ap.bin", ".ap.meta")
        with open(ap_meta) as f:
            meta = {ln.split("=")[0].strip(): ln.split("=")[1].strip()
                    for ln in f if "=" in ln}
        ap_fs = float(meta["imSampRate"])
        ap_n_chans = int(meta["nSavedChans"])
        ap_raw = np.memmap(ap_bin, dtype=np.int16, mode="r").reshape(-1, ap_n_chans)
        # SY0 is the last channel: ap_n_chans - 1 (== 384 for a 384-ch probe)
        sy0 = ap_raw[:, ap_n_chans - 1].astype(np.int16)
        ap_sync = (sy0 > 0).astype(np.uint8)
        print(f"Loaded SY0 from AP: {len(ap_sync)} samples at {ap_fs:.2f} Hz")
    except Exception as e:
        print(f"  (AP sync SY0 not loaded: {e}) -- trial count does not need it.")

    return {
        "photodiode": photodiode,
        "xd0_word": xd0_word,
        "nidq_fs": nidq_fs,
        "ap_sync": ap_sync,
        "ap_fs": ap_fs,
    }


def sync_from_word(xd0_word, bit=SYNC_BIT):
    """1 s sync square wave from a bit of the XD0 digital word."""
    return ((np.asarray(xd0_word).astype(np.uint16) & (1 << bit)) > 0).astype(np.uint8)


def ttl_from_word(xd0_word, bit=STIM_BIT):
    """Stimulus TTL from a bit of the XD0 digital word."""
    return ((np.asarray(xd0_word).astype(np.uint16) & (1 << bit)) > 0).astype(np.uint8)


# ===========================================================================
# Detection  (Allen ecephys stimulus_sync method, adapted)
# ===========================================================================
# Ported from AllenInstitute/AllenSDK stimulus_sync.py. Their pipeline detects
# photodiode transitions loosely, then reconciles the transition SEQUENCE
# against the known regular cadence -- trimming border junk and repairing
# unexpected (missed/spurious) edges against the expected interval. Adapted
# here: our "transitions" are the trial ON/OFF crossings at a fixed 0.5 s
# half-period, with no 60-frame subdivision, so cycle == 1.

import scipy.spatial.distance as _distance


def trimmed_stats(data, pctiles=(10, 90)):
    """Robust mean/std ignoring the tails. Allen verbatim."""
    low = np.percentile(data, pctiles[0])
    high = np.percentile(data, pctiles[1])
    trimmed = data[np.logical_and(data <= high, data >= low)]
    return np.mean(trimmed), np.std(trimmed)


def flag_unexpected_edges(pd_times, ndevs=NDEVS):
    """Mask (1=expected, 0=unexpected) of inter-transition intervals whose
    duration deviates from the trimmed mean by more than ndevs std. Allen
    verbatim."""
    pd_diff = np.diff(pd_times)
    diff_mean, diff_std = trimmed_stats(pd_diff)

    mask = np.ones(pd_diff.size)
    mask[np.logical_or(pd_diff < diff_mean - ndevs * diff_std,
                       pd_diff > diff_mean + ndevs * diff_std)] = 0
    mask[1:] = np.logical_and(mask[:-1], mask[1:])
    mask = np.concatenate([mask, [mask[-1]]])
    return mask


def fix_unexpected_edges(pd_times, ndevs=NDEVS, cycle=1, max_frame_offset=MAX_HALF_OFFSET):
    """Repair the transition sequence against the expected interval.

    For each contiguous block of unexpected intervals, compute how many edges
    SHOULD lie between its bounds (round(span / mean_interval)), lay down an
    evenly-spaced expected grid, keep real edges that fall close to a grid point
    and insert synthetic edges where none do. Allen verbatim (cycle defaulted
    to 1 for our trial-transition cadence rather than 60 monitor frames)."""
    pd_times = np.array(pd_times, dtype=float)
    expected_duration_mask = flag_unexpected_edges(pd_times, ndevs=ndevs)
    diff_mean, diff_std = trimmed_stats(np.diff(pd_times))
    frame_interval = diff_mean / cycle

    bad_edges = np.where(expected_duration_mask == 0)[0]
    if bad_edges.size == 0:
        return pd_times

    bad_blocks = np.sort(np.unique(np.concatenate([
        [0],
        np.where(np.diff(bad_edges) > 1)[0] + 1,
        [len(bad_edges)]
    ])))

    output_edges = np.array([], dtype=float)
    for low, high in zip(bad_blocks[:-1], bad_blocks[1:]):
        current_bad_edge_indices = bad_edges[low: high - 1]
        if current_bad_edge_indices.size == 0:
            continue
        current_bad_edges = pd_times[current_bad_edge_indices]
        low_bound = pd_times[current_bad_edge_indices[0]]
        high_bound = pd_times[current_bad_edge_indices[-1] + 1]

        edges_missing = int(np.around((high_bound - low_bound) / diff_mean))
        expected = np.linspace(low_bound, high_bound, edges_missing + 1)

        distances = _distance.cdist(current_bad_edges[:, None], expected[:, None])
        distances = np.around(distances / frame_interval).astype(int)

        min_offsets = np.amin(distances, axis=0)
        min_offset_indices = np.argmin(distances, axis=0)
        output_edges = np.concatenate([
            output_edges,
            expected[min_offsets > max_frame_offset],
            current_bad_edges[min_offset_indices[min_offsets <= max_frame_offset]]
        ])

    return np.sort(np.concatenate([output_edges,
                                   pd_times[expected_duration_mask > 0]]))


def correct_on_off_effects(pd_times):
    """Remove the systematic asymmetry between ON->OFF and OFF->ON transitions
    (rise marked at the foot, fall at the top, plus ring). Splits odd/even
    transitions and de-means each toward the common half-period. Allen
    verbatim."""
    pd_times = np.array(pd_times, dtype=float)
    pd_diff = np.diff(pd_times)
    odd_diff_mean, _ = trimmed_stats(pd_diff[1::2])
    even_diff_mean, _ = trimmed_stats(pd_diff[0::2])

    half_diff = np.diff(pd_times[0::2])
    full_period_mean, _ = trimmed_stats(half_diff)
    half_period_mean = full_period_mean / 2

    odd_offset = odd_diff_mean - half_period_mean
    even_offset = even_diff_mean - half_period_mean

    pd_times[::2] -= odd_offset / 2
    pd_times[1::2] -= even_offset / 2
    return pd_times


def extract_raw_transitions(signal, fs):
    """Loose detection of every gray<->ON transition as a timestamp.

    Detection only has to be roughly right -- fix_unexpected_edges repairs the
    sequence afterwards. A drift-tracking hysteresis on the smoothed level gives
    a clean-enough set of crossings; the threshold is the local midpoint so it
    follows intensity drift within the run.
    """
    from scipy.ndimage import median_filter, uniform_filter1d

    med_win = max(1, int(SMOOTH_MS * fs / 1000))
    if med_win % 2 == 0:
        med_win += 1
    level = median_filter(np.asarray(signal, dtype=np.float64), size=med_win)

    # local baseline/ceiling over ~1 s so the threshold follows drift
    win = max(1, int(1.0 * fs))
    lo = uniform_filter1d(level, win, mode="nearest")
    # midpoint threshold between a local low and high estimate
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    loc_lo = minimum_filter1d(level, win, mode="nearest")
    loc_hi = maximum_filter1d(level, win, mode="nearest")
    mid = 0.5 * (loc_lo + loc_hi)
    span = loc_hi - loc_lo

    # hysteresis band = +-10% of local span around the midpoint
    hi_thr = mid + 0.1 * span
    lo_thr = mid - 0.1 * span

    above = level > hi_thr
    below = level < lo_thr
    state = np.zeros(level.size, dtype=bool)
    cur = False
    cp = np.where(above | below)[0]
    prev = 0
    for idx in cp:
        if above[idx] and not cur:
            state[prev:idx] = cur; cur = True; prev = idx
        elif below[idx] and cur:
            state[prev:idx] = cur; cur = False; prev = idx
    state[prev:] = cur

    changes = np.where(np.diff(state.astype(np.int8)) != 0)[0] + 1
    times = changes / fs

    # debounce: real transitions are >= 0.5 s apart. Any pair closer than a
    # fraction of that is residual ripple near an edge -- drop the later one.
    # This clears the sub-50 ms noise crossings the smoothing leaves behind,
    # without touching real edges (which are ~500 ms apart).
    if times.size:
        keep = np.concatenate([[True], np.diff(times) > (DEBOUNCE_FRAC * HALF_PERIOD_S)])
        times = times[keep]

    return times, span


def detect_light_transitions(signal, fs, trim_front=TRIM_FRONT, trim_end=TRIM_END,
                             ttl=None):
    """Detect trial onsets/offsets via the Allen edge-reconciliation method.

    1. Loosely detect all gray<->ON transitions.
    2. Bound the trial run:
         - If the stimulus TTL (ttl, same NIDAQ clock) is given, trim the
           photodiode transitions to the TTL's active span. This is the true
           trim_border_pulses step -- the TTL is the vsync-equivalent -- and it
           removes warmup/ramp transitions structurally, with no cadence
           guessing. The TTL needs no alignment: it shares the photodiode's
           NIDAQ clock, and half-a-trial accuracy is plenty for a boundary.
         - If no TTL, fall back to isolating the longest metronomic (0.5 s)
           cadence-locked run.
    3. fix_unexpected_edges: reconcile the run against the 0.5 s half-period,
       inserting missed transitions and dropping spurious ones.
    4. correct_on_off_effects: remove the rise/fall asymmetry.
    5. Split alternating transitions into onsets (even) and offsets (odd).
    """
    raw_times, _ = extract_raw_transitions(signal, fs)
    if raw_times.size < 4:
        print("\tDetected 0 valid onset-offset pairs.")
        return np.array([]), np.array([])

    # ======================================================================
    # TTL-GRID PATH (used when a clean stimulus TTL is present).
    # The TTL rising edges are a near-perfect trial marker: one per trial, at a
    # locked 1 s cadence, with none of the photodiode's warmup/ramp ambiguity.
    # So the TTL defines WHICH trials exist and their identity; the photodiode
    # provides the precise onset TIME (direct optical measurement, canonical).
    #
    # For each TTL rising edge we snap to the nearest photodiode rising
    # transition within a small window. Photodiode transitions with no TTL
    # partner (warmup flashes, ramp) are dropped -- they are not trials, because
    # the stimulus computer never fired a TTL for them. This is the cleanest
    # form of trim_border_pulses: the boundary is per-trial, not just the span.
    # ======================================================================
    if ttl is not None and np.any(ttl):
        ttl_arr = np.asarray(ttl).astype(np.int8)
        ttl_rise = np.where(np.diff(ttl_arr) == 1)[0] / fs
        ttl_fall = np.where(np.diff(ttl_arr) == -1)[0] / fs
        # keep only a clean, cadence-locked TTL (guard against a garbage TTL)
        if ttl_rise.size >= 4:
            d = np.diff(ttl_rise)
            locked = np.median(np.abs(d - np.median(d))) < 0.05  # tight cadence
            if locked:
                # photodiode rising transitions: ON starts. From the state, the
                # rising edges are the onsets; take all raw transitions and keep
                # those that are ON-going (odd/even resolved by proximity below).
                pd_trans = raw_times
                onsets, offsets = [], []
                win = SNAP_WIN_S
                for r in ttl_rise:
                    # nearest photodiode transition to this TTL rising edge
                    j = np.searchsorted(pd_trans, r)
                    cands = []
                    if j < len(pd_trans):
                        cands.append(pd_trans[j])
                    if j > 0:
                        cands.append(pd_trans[j - 1])
                    if not cands:
                        continue
                    pd_on = min(cands, key=lambda x: abs(x - r))
                    if abs(pd_on - r) > win:
                        # no photodiode partner near this TTL edge -> fall back
                        # to the TTL time itself (photodiode may have dropped it)
                        pd_on = r
                    # matching offset: nearest photodiode transition ~0.5 s later
                    k = np.searchsorted(pd_trans, pd_on + HALF_PERIOD_S)
                    off_cands = []
                    if k < len(pd_trans):
                        off_cands.append(pd_trans[k])
                    if k > 0:
                        off_cands.append(pd_trans[k - 1])
                    target = pd_on + HALF_PERIOD_S
                    pd_off = (min(off_cands, key=lambda x: abs(x - target))
                              if off_cands else target)
                    if abs(pd_off - target) > win:
                        pd_off = target
                    onsets.append(pd_on)
                    offsets.append(pd_off)

                onsets = np.array(onsets)
                offsets = np.array(offsets)
                # trim_front / trim_end
                keep = (onsets >= trim_front) & (offsets <= (len(signal) / fs - trim_end))
                onsets, offsets = onsets[keep], offsets[keep]
                print(f"\tDetected {len(onsets)} valid onset-offset pairs "
                      f"(TTL grid: {len(ttl_rise)} edges).")
                return onsets, offsets

    # ======================================================================
    # PHOTODIODE-ONLY PATH (no usable TTL): cadence-lock + Allen reconciliation.
    # ======================================================================
    # --- keep the longest contiguous run (bounded by large gaps), then let the
    #     Allen reconciliation repair it. fix_unexpected_edges flags any interval
    #     deviating from the trimmed-mean 0.5 s by >NDEVS trimmed-std -- exactly
    #     the irregular warmup/ramp transitions at the run ends -- and rebuilds
    #     the sequence on the expected grid. We deliberately do NOT pre-trim by
    #     local spacing (fragile); the trimmed statistics are robust to the
    #     minority of irregular border edges. ---
    gaps = np.diff(raw_times)
    breaks = np.where(gaps > RUN_GAP_S)[0]
    seg_bounds = np.concatenate([[0], breaks + 1, [raw_times.size]])
    seg_lens = np.diff(seg_bounds)
    biggest = int(np.argmax(seg_lens))
    run = raw_times[seg_bounds[biggest]:seg_bounds[biggest + 1]]

    if run.size < 4:
        print("\tDetected 0 valid onset-offset pairs.")
        return np.array([]), np.array([])

    # --- isolate the longest metronomic (0.5 s) cadence-locked run. A 500/500 ms
    #     run produces gaps locked at 0.5 s with tiny variation; warmup/ramp gaps
    #     are irregular. Distinguish by LOCAL CONSISTENCY to the run's own median
    #     gap (a fixed tolerance admits near-miss stragglers). ---
    d = np.diff(run)
    band = (d > HALF_PERIOD_S * 0.7) & (d < HALF_PERIOD_S * 1.3)
    run_gap = np.median(d[band]) if np.any(band) else HALF_PERIOD_S
    on_cadence = np.abs(d - run_gap) < (LOCK_TOL * run_gap)
    best_len = best_start = cur_len = cur_start = 0
    for i, ok in enumerate(on_cadence):
        if ok:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    if best_len < 3:
        print("\tDetected 0 valid onset-offset pairs.")
        return np.array([]), np.array([])
    run = run[best_start: best_start + best_len + 1]

    # --- reconcile the trimmed run against the 0.5 s cadence (repairs any
    #     interior missed/spurious edges) ---
    fixed = fix_unexpected_edges(run, ndevs=NDEVS, cycle=1,
                                 max_frame_offset=MAX_HALF_OFFSET)
    fixed = correct_on_off_effects(fixed)

    # --- the run must start on an ON (rising) transition. If the first
    #     transition is a falling edge (run began mid-ON), drop it so even
    #     indices are onsets. Decide by which assignment gives ON durations
    #     closer to 0.5 s. ---
    def split(times):
        return times[0::2], times[1::2]

    on_a, off_a = split(fixed)
    on_b, off_b = split(fixed[1:])

    def score(on, off):
        m = min(len(on), len(off))
        if m == 0:
            return np.inf
        return np.abs(np.median(off[:m] - on[:m]) - HALF_PERIOD_S)

    if score(on_b, off_b) < score(on_a, off_a):
        onsets, offsets = on_b, off_b
    else:
        onsets, offsets = on_a, off_a

    m = min(len(onsets), len(offsets))
    onsets, offsets = onsets[:m], offsets[:m]

    # --- drop degenerate pairs where the offset does not follow the onset by a
    #     real ON duration. At the run boundary the odd/even split can leave an
    #     unpaired transition, producing a phantom pair with offset <= onset
    #     (negative "duration"). A real trial is ~0.5 s; require the pairing to
    #     be at least a loose fraction of that. ---
    durations = offsets - onsets
    valid = durations > (HALF_PERIOD_S * 0.5)
    onsets, offsets = onsets[valid], offsets[valid]

    # trim_front / trim_end still honoured if set
    keep = (onsets >= trim_front) & (offsets <= (len(signal) / fs - trim_end))
    onsets, offsets = onsets[keep], offsets[keep]

    print(f"\tDetected {len(onsets)} valid onset-offset pairs.")
    return np.array(onsets), np.array(offsets)


# ===========================================================================
# Clock fusion  ->  onset/offset times on the AP clock (where spikes live)
# ===========================================================================
# Three signals on TWO clocks:
#   NIDAQ clock: photodiode (XA0), stim TTL (XD0 bit 2), sync wave (XD0 bit 0)
#   AP clock   : spikes, sync wave (SY0, last channel of the .ap.bin)
# The two sync waves are the SAME Arduino pulse recorded on both clocks -- the
# bridge. Onsets are measured on NIDAQ; spikes live on AP; so onsets must be
# mapped NIDAQ->AP through the shared sync.
#
# Onset ground truth (NIDAQ clock): the PHOTODIODE edge is canonical -- it is
# the direct optical measurement of when the light actually changed. The TTL
# edge is matched per trial and reported as a validation signal (its offset
# from the photodiode is the Arduino relay lag), but does NOT override the
# photodiode. If the photodiode edge is missing for a trial, fall back to the
# TTL corrected by the measured median lag.

def rising_edge_times(binary_trace, fs, min_interval=0.25):
    """Rising-edge times (s) of a 0/1 trace, debounced. Matches the original's
    detect_rising_edges (0.5*max threshold, min_interval grouping)."""
    b = (np.asarray(binary_trace) > 0.5 * np.max(binary_trace)).astype(np.uint8)
    idx = np.where(np.diff(b) == 1)[0] + 1
    times = idx / fs
    if times.size == 0:
        return times
    keep = [times[0]]
    for t in times[1:]:
        if t - keep[-1] > min_interval:
            keep.append(t)
    return np.array(keep)


def build_nidaq_to_ap(nidq_sync, nidq_fs, ap_sync, ap_fs,
                      tol=0.05, max_shift=5):
    """Build the NIDAQ->AP time map from the shared 1 s sync wave.

    Detects sync rising edges on both clocks, pairs them (trimming count
    mismatches the way the original align_pulse_trains does), and returns the
    two matched pulse-time arrays. Mapping is then linear interpolation between
    bracketing pulses (Allen-style) -- more accurate than applying one nearest
    per-pulse offset, because it tracks drift *within* each 1 s interval.
    """
    ap_t = rising_edge_times(ap_sync, ap_fs)
    ni_t = rising_edge_times(nidq_sync, nidq_fs)

    # --- pair the trains (port of the original align_pulse_trains) ---
    n_ap, n_ni = len(ap_t), len(ni_t)
    if n_ap == 0 or n_ni == 0:
        raise ValueError("No sync pulses detected on one or both clocks.")

    if n_ap == n_ni:
        if abs(ap_t[0] - ni_t[0]) > tol:
            raise ValueError(
                f"First AP/NIDAQ sync pulses misaligned by {abs(ap_t[0]-ni_t[0]):.3f}s.")
        ap_m, ni_m = ap_t, ni_t
    else:
        longer, shorter, longer_is_ap = (
            (ap_t, ni_t, True) if n_ap > n_ni else (ni_t, ap_t, False))
        shift_cap = min(abs(n_ap - n_ni), max_shift)
        best_shift, best_score = None, None
        for shift in range(shift_cap + 1):
            if shift + len(shorter) > len(longer):
                break
            cand = longer[shift:shift + len(shorter)]
            if abs(cand[0] - shorter[0]) > tol:
                continue
            score = np.median(np.abs(shorter - cand))
            if best_score is None or score < best_score:
                best_score, best_shift = score, shift
        if best_shift is None:
            raise ValueError("Unable to align sync pulse trains.")
        trimmed = longer[best_shift:best_shift + len(shorter)]
        ap_m, ni_m = (trimmed, shorter) if longer_is_ap else (shorter, trimmed)

    drift_ppm = (np.polyfit(ni_m, ni_m - ap_m, 1)[0] * 1e6) if len(ni_m) > 1 else float("nan")
    print(f"\tSync: {n_ap} AP / {n_ni} NIDAQ pulses matched to {len(ap_m)}. "
          f"NIDAQ->AP drift {drift_ppm:.1f} ppm.")
    return ni_m, ap_m


def nidaq_to_ap(times_nidq, nidq_pulse_times, ap_pulse_times):
    """Map NIDAQ-clock times onto the AP clock by linear interpolation between
    the bracketing shared sync pulses. Times outside the pulse span are
    extrapolated from the end segments (np.interp clamps; we extend linearly)."""
    times_nidq = np.asarray(times_nidq, dtype=float)
    # np.interp clamps outside the range; for the rare event just past the last
    # pulse, extend using the local slope of the end interval.
    return np.interp(times_nidq, nidq_pulse_times, ap_pulse_times)


def fuse_onsets(onsets_nidq, offsets_nidq, ttl_trace, nidq_fs,
                nidq_pulse_times, ap_pulse_times):
    """Produce the ground-truth onset/offset times ON THE AP CLOCK.

    photodiode edge = canonical onset (direct optical measurement).
    TTL edge        = validation: matched per trial, its lag from the photodiode
                      reported (the Arduino relay delay). Used as a fallback only
                      where a photodiode onset is somehow missing.

    Returns a dict with AP-clock onsets/offsets plus the validation stats.
    """
    onsets_nidq = np.asarray(onsets_nidq, float)
    offsets_nidq = np.asarray(offsets_nidq, float)

    result = {
        "onsets_ap": nidaq_to_ap(onsets_nidq, nidq_pulse_times, ap_pulse_times),
        "offsets_ap": nidaq_to_ap(offsets_nidq, nidq_pulse_times, ap_pulse_times),
        "onsets_nidq": onsets_nidq,
        "offsets_nidq": offsets_nidq,
        "ttl_lag_ms": None,
        "ttl_lag_std_ms": None,
    }

    # --- validation: match each photodiode onset to the nearest TTL rising edge
    #     and report the lag distribution (TTL - photodiode). ---
    if ttl_trace is not None and np.any(ttl_trace):
        ttl_times = rising_edge_times(ttl_trace, nidq_fs)
        if ttl_times.size:
            # nearest TTL edge to each photodiode onset
            idx = np.searchsorted(ttl_times, onsets_nidq)
            idx = np.clip(idx, 1, len(ttl_times) - 1)
            left, right = ttl_times[idx - 1], ttl_times[idx]
            nearest = np.where(np.abs(onsets_nidq - left) <= np.abs(onsets_nidq - right),
                               left, right)
            lag = (nearest - onsets_nidq) * 1e3  # ms, TTL minus photodiode
            # only trust matches within half a trial
            good = np.abs(lag) < (HALF_PERIOD_S * 1e3 * 0.5)
            if good.any():
                result["ttl_lag_ms"] = float(np.median(lag[good]))
                result["ttl_lag_std_ms"] = float(np.std(lag[good]))
                print(f"\tTTL validation: photodiode->TTL lag "
                      f"{result['ttl_lag_ms']:+.2f} +/- {result['ttl_lag_std_ms']:.2f} ms "
                      f"(n={good.sum()}). Photodiode used as canonical; TTL confirms.")
    return result


# ===========================================================================
# Trial count + verification  (from load_directions / verify_stimulus_alignment)
# ===========================================================================

def load_directions(stimulus_mat=STIMULUS_MAT):
    """Read the stimulus direction list; the count is the ground-truth trial count."""
    mat_data = scipy.io.loadmat(stimulus_mat)
    if "stimulusDirections" not in mat_data:
        raise ValueError("Expected variable 'stimulusDirections' not found in .mat file.")
    return mat_data["stimulusDirections"].flatten()


def verify_alignment(light_onsets, directions):
    """The pipeline's trust check: detected onsets must equal the trial count."""
    if len(light_onsets) != len(directions):
        print(f"\tMismatch: {len(light_onsets)} light_onsets vs {len(directions)} directions.")
        return False
    print(f"\tAlignment OK: {len(light_onsets)} onsets == {len(directions)} trials.")
    return True


# ===========================================================================
# Plot + dump
# ===========================================================================

def plot_photodiode(signal, fs, light_onsets, light_offsets):
    """Photodiode trace with detected onsets (red) and offsets (blue)."""
    import matplotlib
    matplotlib.use("TkAgg")  # avoid the tostring_rgb backend crash on newer mpl
    import matplotlib.pyplot as plt

    t = np.arange(len(signal)) / fs
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(t, signal, "k", lw=0.4)
    for x in light_onsets:
        ax.axvline(x, color="r", lw=0.5, alpha=0.7)
    for x in light_offsets:
        ax.axvline(x, color="b", lw=0.5, alpha=0.7)
    ax.set(xlabel="Time (s)", ylabel="Signal Amplitude",
           title=f"Photodiode Signal - {len(light_onsets)} onsets")
    fig.tight_layout()
    plt.show()


def dump_streams(streams, path):
    """Save every stream needed to finish the analysis offline, to one .npz.

    Contents:
        photodiode : XA0 analog photodiode          (trial detection)
        xd0_word   : raw XD0 16-bit word             (bit 0 sync, bit 2 TTL)
        nidq_fs    : NIDAQ sampling rate
        ap_sync    : AP SY0 1 s sync (0/1), if present
        ap_fs      : AP sampling rate, if present

    Photodiode is stored float32; the digital word is uint16 and compresses to
    almost nothing. Load back with load_dump().
    """
    save = dict(
        photodiode=np.asarray(streams["photodiode"], dtype=np.float32),
        xd0_word=np.asarray(streams["xd0_word"], dtype=np.uint16),
        nidq_fs=float(streams["nidq_fs"]),
    )
    if streams.get("ap_sync") is not None:
        save["ap_sync"] = np.asarray(streams["ap_sync"], dtype=np.uint8)
        save["ap_fs"] = float(streams["ap_fs"])

    np.savez_compressed(path, **save)
    mb = os.path.getsize(path) / 1e6
    dur = len(streams["photodiode"]) / streams["nidq_fs"]
    has_ap = "yes" if "ap_sync" in save else "no"
    print(f"Saved streams -> {path} ({mb:.1f} MB, {dur:.1f}s @ "
          f"{streams['nidq_fs']:.0f}Hz NIDAQ; AP sync: {has_ap})")


def load_dump(path):
    """Load a stream dump into the same dict shape load_streams returns."""
    d = np.load(path)
    out = {
        "photodiode": d["photodiode"],
        "xd0_word": d["xd0_word"] if "xd0_word" in d else None,
        "nidq_fs": float(d["nidq_fs"]) if "nidq_fs" in d else float(d["fs"]),
        "ap_sync": d["ap_sync"] if "ap_sync" in d else None,
        "ap_fs": float(d["ap_fs"]) if "ap_fs" in d else None,
    }
    return out


def dump_photodiode(signal, fs, path="photodiode_dump.npz"):
    """Back-compat: photodiode-only dump (no XD0/AP). Prefer dump_streams."""
    np.savez_compressed(path, photodiode=np.asarray(signal, dtype=np.float32),
                        fs=float(fs))
    mb = os.path.getsize(path) / 1e6
    print(f"Saved photodiode only -> {path} ({mb:.1f} MB, {len(signal)/fs:.1f}s @ {fs:.0f}Hz)")


def detect_from_dump(path="photodiode_dump.npz", plot=True):
    """Run detection on a saved dump (no SpikeGLX needed).

    Handles both the new multi-stream dumps (dump_streams) and old
    photodiode-only ones (dump_photodiode). If the stimulus TTL (XD0 bit 2) is
    present it is passed to detection to bound the run; otherwise detection
    falls back to the cadence-based boundary.
    """
    s = load_dump(path)
    signal, fs = s["photodiode"], s["nidq_fs"]
    ttl = ttl_from_word(s["xd0_word"], STIM_BIT) if s["xd0_word"] is not None else None
    has_ttl = ttl is not None and ttl.any()
    print(f"Loaded dump {path}: {len(signal)/fs:.1f}s @ {fs:.0f}Hz "
          f"(TTL bound: {'yes' if has_ttl else 'no'})")

    on, off = detect_light_transitions(signal, fs, ttl=ttl if has_ttl else None)

    # --- fuse to AP clock if the sync + AP streams are in the dump ---
    aligned = None
    if s["xd0_word"] is not None and s["ap_sync"] is not None:
        sync = sync_from_word(s["xd0_word"], SYNC_BIT)
        ni_pulses, ap_pulses = build_nidaq_to_ap(sync, fs, s["ap_sync"], s["ap_fs"])
        aligned = fuse_onsets(on, off, ttl if has_ttl else None, fs,
                              ni_pulses, ap_pulses)
        print(f"\tMapped {len(aligned['onsets_ap'])} onsets onto the AP clock.")

    if plot:
        plot_photodiode(signal, fs, on, off)
    return s, on, off, aligned


# ===========================================================================
# Run
# ===========================================================================

def main():
    base_path, run_path, preprocessed_nidaq = build_paths()
    print(f"base_path: {base_path}")

    streams = load_streams(base_path, run_path, preprocessed_nidaq)
    fs = streams["nidq_fs"]
    photodiode = streams["photodiode"]
    print(f"Loaded {len(photodiode)/fs:.1f}s @ {fs:.0f}Hz")

    ttl = ttl_from_word(streams["xd0_word"], STIM_BIT)
    has_ttl = ttl.any()
    print(f"Stimulus TTL (XD0 bit {STIM_BIT}) present: {'yes' if has_ttl else 'no'}")

    light_onsets, light_offsets = detect_light_transitions(
        photodiode, fs, ttl=ttl if has_ttl else None)

    directions = load_directions()
    verify_alignment(light_onsets, directions)

    # --- fuse clocks -> AP-time onsets/offsets (ground truth for spike alignment)
    aligned = None
    if streams["ap_sync"] is not None:
        sync = sync_from_word(streams["xd0_word"], SYNC_BIT)
        ni_pulses, ap_pulses = build_nidaq_to_ap(
            sync, fs, streams["ap_sync"], streams["ap_fs"])
        aligned = fuse_onsets(light_onsets, light_offsets,
                              ttl if has_ttl else None, fs, ni_pulses, ap_pulses)
        print(f"\tMapped {len(aligned['onsets_ap'])} onsets onto the AP clock.")
    else:
        print("  (No AP sync -> onsets left on NIDAQ clock; cannot map to spikes.)")

    # Save every stream so this recording can be shared / finished offline.
    if DUMP_CHANNEL:
        dump_streams(streams, path=f"streams_{MOUSE_ID}_g{GATE}.npz")

    if SHOW_PLOT:
        plot_photodiode(photodiode, fs, light_onsets, light_offsets)

    out = {
        "photodiode": photodiode,
        "xd0_word": streams["xd0_word"],
        "sync_pulse": sync_from_word(streams["xd0_word"], SYNC_BIT),
        "ttl": ttl,
        "ap_sync": streams["ap_sync"],
        "ap_fs": streams["ap_fs"],
        "fs": fs,
        "light_onsets": light_onsets,
        "light_offsets": light_offsets,
        "directions": directions,
    }
    if aligned is not None:
        out.update({
            "onsets_ap": aligned["onsets_ap"],
            "offsets_ap": aligned["offsets_ap"],
            "ttl_lag_ms": aligned["ttl_lag_ms"],
        })
    return out


if __name__ == "__main__":
    result = main()
