"""OPTIONAL neuroscience-constrained extension (guide section 17). Disabled by default; core never imports this at import time.

Requires `fooof==1.1.1` and a written literature gate (reports/biomarker_preregistration.md)."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .config import derived_dir, metadata_dir
from .features import _fit_sphere_center
from .utils import write_tsv

FOOOF_SETTINGS = dict(peak_width_limits=[1, 8], max_n_peaks=6, min_peak_height=0.1, peak_threshold=2.0,
                      aperiodic_mode="fixed", verbose=False)
FIT_RANGE = (2.0, 40.0)
R2_MIN = 0.90


def extension_psd(epochs_volts: np.ndarray, sfreq: float) -> np.ndarray:
    """Welch 1000-sample windows, n_fft=1000, no overlap, Hann (0.25 Hz grid); linear PSD averaged over epochs -> [C,F]."""
    psd, freqs = mne.time_frequency.psd_array_welch(epochs_volts, sfreq=sfreq, fmin=1.0, fmax=45.0, n_fft=1000, n_per_seg=1000,
                                                    n_overlap=0, window="hann", average="mean", remove_dc=True, verbose=False)
    return psd.mean(axis=0)


def _need_fooof():
    try:
        import fooof  # noqa
        from fooof import FOOOF
    except ImportError as e:
        raise RuntimeError("optional extension needs `pip install fooof==1.1.1`") from e
    return FOOOF


def fit_spectrum(freqs: np.ndarray, psd_linear: np.ndarray) -> dict:
    """FOOOF 1.1.1 fit on LINEAR PSD (V^2/Hz) in 2-40 Hz. Unreliable fits (R^2 < 0.90) and absent alpha peaks -> NaN (never 0)."""
    FOOOF = _need_fooof()
    sel = (freqs >= FIT_RANGE[0]) & (freqs <= FIT_RANGE[1])
    out = dict(exponent=np.nan, paf_hz=np.nan, r2=np.nan, error=np.nan)
    fm = FOOOF(**FOOOF_SETTINGS)
    try:
        fm.fit(freqs[sel], np.maximum(psd_linear[sel], 1e-30), list(FIT_RANGE))
    except Exception:
        return out
    out.update(r2=float(fm.r_squared_), error=float(fm.error_))
    if not np.isfinite(fm.r_squared_) or fm.r_squared_ < R2_MIN:
        return out
    out["exponent"] = float(fm.aperiodic_params_[1])
    if len(fm.peak_params_):
        pk = fm.peak_params_[(fm.peak_params_[:, 0] >= 8) & (fm.peak_params_[:, 0] <= 13)]
        if len(pk):
            out["paf_hz"] = float(pk[np.argmax(pk[:, 1]), 0])  # highest-amplitude peak within 8-13 Hz
    return out


def closest_sensors(ch_names, ch_pos, anchors, max_deg=20.0):
    """Exact standard label if present, else the nearest distinct sensor within `max_deg` of each anchor in head directions."""
    out = {}
    low = {c.lower(): c for c in ch_names}
    m = mne.channels.make_standard_montage("standard_1005")
    apos = m.get_positions()["ch_pos"]
    unresolved = [a for a in anchors if a.lower() not in low]
    for a in anchors:
        if a.lower() in low:
            out[a] = dict(channel=low[a.lower()], method="label", angle_deg=0.0)
    if unresolved and ch_pos:
        known = [c for c in ch_names if c in ch_pos]
        P = np.array([ch_pos[c] for c in known]); P = P - _fit_sphere_center(P); P /= np.linalg.norm(P, axis=1, keepdims=True)
        A = np.array([apos[a] for a in apos]); c0 = _fit_sphere_center(A)
        used = {v["channel"] for v in out.values()}
        for a in unresolved:
            v = apos[a] - c0; v /= np.linalg.norm(v)
            cosv = P @ v
            order = np.argsort(-cosv)
            for j in order:
                if known[j] in used:
                    continue
                ang = float(np.degrees(np.arccos(np.clip(cosv[j], -1, 1))))
                if ang <= max_deg:
                    out[a] = dict(channel=known[j], method="geometry", angle_deg=ang); used.add(known[j])
                break
    return out


def compute_biomarkers(cfg: dict, variant: str = "standard") -> pd.DataFrame:
    _need_fooof()
    import json

    d = derived_dir(cfg, variant)
    coh = pd.read_csv(d / "participants.tsv", sep="\t")
    pos = json.loads((d / "psd" / "montage.json").read_text()) if (d / "psd" / "montage.json").exists() else None
    rows, mapping = [], None
    for pid in coh.participant_id:
        z = np.load(d / "psd" / f"{pid}.npz", allow_pickle=False)
        if "psd_ext_mean" not in z.files:
            raise RuntimeError("psd_ext_mean missing: re-run preprocess with extensions.neuroscience_constrained=true")
        ch = list(map(str, z["channel_names"]))
        P, fr = z["psd_ext_mean"], np.linspace(1.0, 45.0, z["psd_ext_mean"].shape[1])
        if mapping is None:
            beta = closest_sensors(ch, pos, ["C3", "Cz", "C4"])
            post = closest_sensors(ch, pos, ["P3", "Pz", "P4", "O1", "Oz", "O2"])
            mapping = dict(beta=beta, posterior=post)
            write_tsv(pd.DataFrame([dict(roi=k, anchor=a, **v) for k, dd in mapping.items() for a, v in dd.items()]), metadata_dir(cfg) / "biomarker_sensor_mapping.tsv")
        row = dict(participant_id=pid)
        # sensorimotor beta: log10 absolute 13-30 Hz power of median linear PSD over C3/Cz/C4 (all three required)
        if len(mapping["beta"]) == 3:
            idx = [ch.index(v["channel"]) for v in mapping["beta"].values()]
            m = (fr >= 13) & (fr <= 30)
            row["bio__beta_log10"] = float(np.log10(np.trapezoid(np.median(P[idx], axis=0)[m], fr[m])))
        else:
            row["bio__beta_log10"] = np.nan
        if len(mapping["posterior"]) >= 3:
            idx = [ch.index(v["channel"]) for v in mapping["posterior"].values()]
            row["bio__paf_hz"] = fit_spectrum(fr, np.median(P[idx], axis=0))["paf_hz"]
        else:
            row["bio__paf_hz"] = np.nan
        row["bio__aperiodic_exponent"] = fit_spectrum(fr, np.median(P, axis=0))["exponent"]
        rows.append(row)
    df = pd.DataFrame(rows)
    write_tsv(df, d / "biomarkers.tsv")
    miss = df.drop(columns="participant_id").isna().mean()
    write_tsv(miss.rename("missing_fraction").reset_index(), metadata_dir(cfg) / "biomarker_missingness.tsv")
    return df


def feasibility(df: pd.DataFrame) -> list[str]:
    """Preregistered rule: any biomarker missing in >30% of the cohort makes the panel infeasible."""
    miss = df.drop(columns="participant_id").isna().mean()
    return [c for c, v in miss.items() if v > 0.30]
