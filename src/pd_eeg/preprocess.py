"""Participant-local, target-blind EEG cleaning and QC (guide section 7).

preprocess_recording(raw, cfg, variant) -> (epochs, qc)
  epochs: float64 array (n_epochs, n_eeg_channels, epoch_samples) in VOLTS
Per-epoch PSDs are cached by `preprocess_participant` for the feature stage.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")


# ------------------------------------------------------------------ helpers (unit-tested)
def union_duration(intervals, sfreq: float) -> float:
    """Measure (seconds) of the union of half-open sample intervals [start, stop)."""
    if len(intervals) == 0:
        return 0.0
    iv = sorted((int(a), int(b)) for a, b in intervals)
    total, cur_a, cur_b = 0, iv[0][0], iv[0][1]
    for a, b in iv[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total / sfreq


def epoch_starts(n_samples: int, epoch_len: int, step: int, bad_mask: np.ndarray | None = None):
    """Half-open windows [s, s+epoch_len); windows touching a bad span are skipped."""
    out = []
    s = 0
    while s + epoch_len <= n_samples:
        if bad_mask is None or not bad_mask[s:s + epoch_len].any():
            out.append(s)
        s += step
    return out


def check_units(data_volts: np.ndarray) -> str | None:
    """Return an error message if the EEG looks like it is not in volts."""
    sd = float(np.nanmedian(np.nanstd(data_volts, axis=1)))
    if sd > 1e-2:
        return f"median channel SD {sd:.3g} V is implausibly large (units not volts?)"
    if sd < 1e-9:
        return f"median channel SD {sd:.3g} V is implausibly small (units not volts?)"
    return None


# Annotations that mark a discontinuity in the recording (EEGLAB 'boundary', EGI 'break cnt'). Only their ONSET is
# used: in ds007526 'break cnt' durations sometimes span the whole file, so the duration is not a bad span.
DISCONTINUITY_EVENTS = ("boundary", "break cnt")


def _bad_annotation_mask(raw) -> np.ndarray:
    """True = sample unusable. 'bad*' annotations mark their full span; discontinuity events mark the single sample
    at their onset (if after the first sample), so no window can straddle a discontinuity."""
    m = np.zeros(raw.n_times, bool)
    sf = raw.info["sfreq"]
    for ann in raw.annotations:
        desc = str(ann["description"]).lower()
        a = int(round((ann["onset"] - raw.first_time) * sf))
        if desc.startswith("bad"):
            b = int(round((ann["onset"] - raw.first_time + ann["duration"]) * sf))
            m[max(a, 0):max(b, 0)] = True
        elif desc in DISCONTINUITY_EVENTS and 0 < a < raw.n_times:
            m[a] = True
    return m


def drop_nonfinite_dig(raw) -> list[str]:
    """Rebuild the montage from channels with finite positions only.

    ds007526: electrodes.tsv gives the reference VREF position 'n/a'; mne-bids keeps it as a NaN digitization point,
    which makes the head-sphere fit (and therefore every spherical-spline interpolation) fail with an SVD error even
    after VREF is dropped. Returns the channels left without a position."""
    mont = raw.get_montage()
    if mont is None:
        return []
    pos = mont.get_positions()
    bad = [k for k, v in pos["ch_pos"].items() if not np.isfinite(v).all()]
    if not bad:
        return []
    ch_pos = {k: v for k, v in pos["ch_pos"].items() if np.isfinite(v).all()}
    new = mne.channels.make_dig_montage(ch_pos=ch_pos, nasion=pos["nasion"], lpa=pos["lpa"], rpa=pos["rpa"],
                                        hsp=pos["hsp"], hpi=pos["hpi"], coord_frame=pos["coord_frame"])
    raw.set_montage(new, on_missing="ignore")
    return bad


def read_recording(path, cfg):
    path = Path(path)
    if path.suffix == ".npz":
        from .synthetic import load_synthetic_raw

        return load_synthetic_raw(path)
    root = Path(cfg["data"]["raw_root"])
    if (root / "dataset_description.json").exists():
        # BIDS dataset: read with mne-bids (applies channels.tsv / electrodes.tsv / coordsystem.json). A failure
        # here is an error, never a silent fallback that would drop electrode positions or channel status.
        import mne_bids

        bp = mne_bids.get_bids_path_from_fname(path)
        bp.root = root
        with warnings.catch_warnings():
            # mne-bids echoes unmapped participants.tsv columns (incl. clinical scores) as a warning: keep the
            # target-blind preprocessing logs free of outcome values.
            warnings.filterwarnings("ignore", message="Unable to map the following column")
            raw = mne_bids.read_raw_bids(bp, verbose=False).load_data()
        raw.info["subject_info"] = None   # do not carry clinical/demographic fields through preprocessing
        drop_nonfinite_dig(raw)
    else:
        raw = mne.io.read_raw(path, preload=True, verbose=False)
    eog = [c for c in (cfg["data"].get("eog_channels") or []) if c in raw.ch_names]
    if eog:                                   # genuine EOG channels declared in the config
        raw.set_channel_types({c: "eog" for c in eog})
    if raw.get_montage() is None and cfg["data"].get("montage_name"):
        # ONLY if the researcher verified this layout against the dataset's electrode files (config comment)
        raw.set_montage(mne.channels.make_standard_montage(cfg["data"]["montage_name"]), match_case=False, on_missing="ignore")
    return raw


def select_channels(raw, cfg):
    """Return (eeg_names, aux_names). Never infer anatomy from labels."""
    pat = cfg["data"].get("scalp_channel_pattern")
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    eeg = [c for c, t in types.items() if t == "eeg"]
    if pat:
        eeg = [c for c in eeg if re.fullmatch(pat, c)]
    aux = [c for c, t in types.items() if t in ("eog", "ecg")]
    return eeg, aux


# ------------------------------------------------------------------ main
def preprocess_recording(raw, cfg, variant: str = "standard", rng_seed: int = 0):
    p = cfg["preprocessing"]
    qc = dict(variant=variant, failure=None, notes=[])
    sf_native = raw.info["sfreq"]
    qc["native_sfreq_hz"] = sf_native
    qc["native_duration_s"] = raw.n_times / sf_native
    eeg, aux = select_channels(raw, cfg)
    qc["raw_channel_count"] = len(raw.ch_names)
    qc["eeg_channel_count"] = len(eeg)
    qc["aux_channels"] = aux
    if len(eeg) < 4:
        qc["failure"] = "too_few_eeg_channels"
        return None, qc
    raw = raw.copy().pick(eeg + aux)
    msg = check_units(raw.get_data(picks="eeg"))
    if msg:
        qc["failure"] = "units: " + msg
        return None, qc
    # raw PSD (coarse) for before/after QC plots
    d0 = raw.get_data(picks="eeg")[:, : int(60 * sf_native)]
    pr, fr = mne.time_frequency.psd_array_welch(d0, sf_native, fmin=1, fmax=min(45, sf_native / 2 - 1), n_fft=int(2 * sf_native), verbose=False)
    qc["psd_raw"] = (fr.tolist(), np.median(pr, axis=0).tolist())   # (freqs, median-over-channels PSD in V^2/Hz)

    nyq = sf_native / 2
    if nyq <= p["lowpass_hz"]:
        qc["failure"] = f"native Nyquist {nyq} Hz cannot support {p['lowpass_hz']} Hz low-pass"
        return None, qc
    line = cfg["data"].get("line_frequency_hz")
    if line and line < nyq:
        raw.notch_filter(line, picks="eeg", verbose=False)
        qc["notch_hz"] = line
    else:
        qc["notes"].append("no notch applied (line frequency unknown or above Nyquist)")
    raw.filter(p["highpass_hz"], p["lowpass_hz"], picks="eeg", method="fir", phase="zero", fir_design="firwin", verbose=False)
    qc["filter"] = dict(l_freq=p["highpass_hz"], h_freq=p["lowpass_hz"], phase="zero", fir_design="firwin")
    # annotations are carried through resample; we also keep an explicit bad mask
    bad_mask = _bad_annotation_mask(raw)
    target = float(p["target_sfreq_hz"])
    if abs(sf_native - target) > 1e-9:
        raw.resample(target, verbose=False)
        # nearest-neighbour resample of bad mask
        idx = np.minimum((np.arange(raw.n_times) * sf_native / target).astype(int), len(bad_mask) - 1)
        bad_mask = bad_mask[idx]
        if sf_native < target:
            qc["notes"].append(f"upsampled {sf_native}->{target}; usable range limited by native Nyquist")
    sf = raw.info["sfreq"]
    epoch_len = int(round(p["epoch_seconds"] * sf))
    step = int(round((p["epoch_seconds"] - p["epoch_overlap_seconds"]) * sf))

    # ---- persistent bad channels from non-overlapping preliminary windows
    X = raw.get_data(picks="eeg")
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    starts = epoch_starts(X.shape[1], epoch_len, epoch_len, bad_mask)
    bads = set(c for c in raw.info["bads"] if c in names)
    if len(starts):
        ptp = np.stack([np.ptp(X[:, s:s + epoch_len], axis=1) for s in starts], axis=1)  # ch x win
        frac = ((ptp < p["flat_peak_to_peak_volts"]) | (ptp > p["reject_peak_to_peak_volts"])).mean(axis=1)
        bads |= {n for n, f in zip(names, frac) if f >= p["bad_channel_window_fraction"]}
    qc["bad_channels"] = sorted(bads)
    if len(bads) > p["maximum_bad_channel_fraction"] * len(names):
        qc["failure"] = f"bad channel fraction {len(bads)}/{len(names)} exceeds limit"
        return None, qc
    raw.info["bads"] = sorted(bads)

    # ---- optional ICA (sensitivity), before interpolation / re-reference
    if variant == "ica":
        eog_names = [c for c in raw.ch_names if raw.get_channel_types([c])[0] == "eog"]
        if not eog_names:
            qc["failure"] = "ica_infeasible: no genuine EOG channel (frontal-proxy variant must be declared separately)"
            return None, qc
        picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
        n_comp = int(min(p["ica"]["n_components_max"], len(picks) - 1))
        ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica", max_iter=p["ica"]["max_iter"],
                                    random_state=rng_seed, fit_params=dict(tol=1e-3))
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            ica.fit(raw, picks=picks, verbose=False)
        if getattr(ica, "n_iter_", 0) and ica.n_iter_ >= p["ica"]["max_iter"]:
            qc["failure"] = "ica_not_converged"
            return None, qc
        try:
            idx, scores = ica.find_bads_eog(raw, ch_name=eog_names[0], threshold=p["ica"]["eog_zscore"], verbose=False)
        except Exception as e:  # pragma: no cover
            qc["failure"] = f"ica_eog_detection_failed: {e}"
            return None, qc
        if n_comp < 12 and p["ica"]["eog_zscore"] >= 2.5:
            qc["notes"].append(f"ica: with only {n_comp} components a z-threshold of {p['ica']['eog_zscore']} may be unattainable (max possible z grows with n)")
        ica.exclude = list(idx)
        ica.apply(raw, verbose=False)
        qc["ica_excluded_components"] = [int(i) for i in idx]
        qc["ica_n_components"] = n_comp

    # ---- interpolate, then common-average reference (EEG only, no projection)
    if bads:
        try:
            raw.interpolate_bads(reset_bads=True, verbose=False)
        except Exception as e:
            qc["failure"] = f"interpolation_failed: {e}"
            return None, qc
    qc["interpolated_channels"] = sorted(bads)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    X = raw.get_data(picks="eeg")
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]

    # ---- epochs (half-open, 1000-sample at 250 Hz, step 500)
    starts = epoch_starts(X.shape[1], epoch_len, step, bad_mask)
    keep, reasons = [], []
    for s in starts:
        seg = X[:, s:s + epoch_len]
        ptp = np.ptp(seg, axis=1)
        if (ptp > p["reject_peak_to_peak_volts"]).any():
            reasons.append((s, "high_ptp"))
        elif (ptp < p["flat_peak_to_peak_volts"]).any():
            reasons.append((s, "flat"))
        else:
            keep.append(s)
    qc["epochs_total"] = len(starts)
    qc["epochs_retained"] = len(keep)
    qc["epoch_rejections"] = reasons
    qc["retained_intervals"] = [(int(s), int(s + epoch_len)) for s in keep]
    qc["unique_clean_seconds"] = union_duration(qc["retained_intervals"], sf)
    qc["processed_sfreq_hz"] = sf
    qc["channel_names"] = names
    try:
        mont = raw.get_montage()
        qc["montage_available"] = mont is not None
        qc["ch_pos"] = {k: list(map(float, v)) for k, v in mont.get_positions()["ch_pos"].items()} if mont else None
    except Exception:
        qc["montage_available"] = False
        qc["ch_pos"] = None
    qc["processed_duration_s"] = X.shape[1] / sf
    epochs = np.stack([X[:, s:s + epoch_len] for s in keep]) if keep else np.zeros((0, len(names), epoch_len))
    return epochs, qc


def preprocess_participant(paths, cfg, variant="standard", seed=0):
    """Several runs of the same visit: preprocess separately, concatenate epochs (never across run boundaries)."""
    all_ep, qcs = [], []
    names = None
    uniq = 0.0
    for k, pth in enumerate(paths):
        raw = read_recording(pth, cfg)
        ep, qc = preprocess_recording(raw, cfg, variant, rng_seed=seed + k)
        qc["path"] = str(pth)
        qcs.append(qc)
        if ep is None:
            continue
        if names is None:
            names = qc["channel_names"]
        elif names != qc["channel_names"]:
            qcs[-1]["failure"] = "channel schema differs between runs of the same visit"
            continue
        all_ep.append(ep)
        uniq += qc["unique_clean_seconds"]
    failure = None
    if not all_ep:
        failure = "; ".join(str(q["failure"]) for q in qcs)
        return None, names, dict(runs=qcs, failure=failure, unique_clean_seconds=0.0)
    if uniq < cfg["preprocessing"]["minimum_unique_clean_seconds"]:
        failure = f"unique clean seconds {uniq:.1f} < {cfg['preprocessing']['minimum_unique_clean_seconds']}"
    return np.concatenate(all_ep), names, dict(runs=qcs, failure=failure, unique_clean_seconds=uniq)
