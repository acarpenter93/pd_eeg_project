"""Reproducible SYNTHETIC EEG + clinical tables for software tests. Never a scientific result."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .utils import derive_seed, write_tsv

SYN_CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz", "C3", "Cz", "C4", "T7", "T8", "P3", "Pz", "P4", "O1", "Oz", "O2"]
SYN_SFREQ = 250.0


def _pink(rng, n, n_ch, sfreq):
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    amp = np.ones_like(freqs)
    amp[1:] = 1.0 / np.sqrt(freqs[1:])
    amp[0] = 0
    spec = (rng.standard_normal((n_ch, len(freqs))) + 1j * rng.standard_normal((n_ch, len(freqs)))) * amp
    x = np.fft.irfft(spec, n=n, axis=1)
    return x / x.std(axis=1, keepdims=True)


def simulate_participant(pid: str, severity_z: float, seed: int, duration: float = 110.0,
                         line_hz: float = 60.0) -> mne.io.RawArray:
    """severity_z: standardized latent severity. Posterior alpha falls, central beta rises with severity."""
    rng = np.random.default_rng(seed)
    n = int(duration * SYN_SFREQ)
    t = np.arange(n) / SYN_SFREQ
    nch = len(SYN_CHANNELS)
    x = 12e-6 * _pink(rng, n, nch, SYN_SFREQ)
    for i, ch in enumerate(SYN_CHANNELS):
        post = ch.startswith(("P", "O"))
        cen = ch.startswith("C")
        a_amp = (6e-6 if post else 2e-6) * (1.0 - 0.35 * severity_z)
        b_amp = (4e-6 if cen else 1.5e-6) * (1.0 + 0.35 * severity_z)
        x[i] += a_amp * np.sin(2 * np.pi * (10.0 + 0.2 * rng.standard_normal()) * t + rng.uniform(0, 6.28))
        x[i] += b_amp * np.sin(2 * np.pi * (21.0 + 0.5 * rng.standard_normal()) * t + rng.uniform(0, 6.28))
        x[i] += 3e-6 * np.sin(2 * np.pi * line_hz * t)
    # eye blinks on frontal channels + EOG
    eog = 5e-6 * rng.standard_normal(n)
    for tb in rng.uniform(5, duration - 5, size=int(duration / 6)):
        k = np.exp(-0.5 * ((t - tb) / 0.08) ** 2)
        eog += 120e-6 * k
        for i, ch in enumerate(SYN_CHANNELS):
            if ch.startswith("Fp"):
                x[i] += 70e-6 * k
            elif ch.startswith("F"):
                x[i] += 25e-6 * k
    # a short high-amplitude burst (artifact) to exercise epoch rejection
    s0 = int(rng.uniform(20, duration - 20) * SYN_SFREQ)
    x[:, s0:s0 + 250] += 400e-6 * rng.standard_normal((nch, 250))
    data = np.vstack([x, eog[None]])
    info = mne.create_info(SYN_CHANNELS + ["EOG"], SYN_SFREQ, ["eeg"] * nch + ["eog"])
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    return raw


def make_synthetic_dataset(out_dir, n_participants: int = 36, seed: int = 20261203,
                           duration: float = 110.0, n_controls: int = 6) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(derive_seed(seed, "synthetic_clinical"))
    rows = []
    for i in range(n_participants + n_controls):
        pid = f"sub-{i + 1:03d}"
        is_pd = i < n_participants
        z = rng.standard_normal()
        age = float(np.clip(rng.normal(66, 7), 45, 88))
        updrs = float(np.clip(round(32 + 11 * z + 0.25 * (age - 66) + rng.normal(0, 6)), 0, 132)) if is_pd else np.nan
        rows.append(dict(participant_id=pid, group="PD" if is_pd else "HC", updrs3=updrs, age_years=age,
                         sex=str(rng.choice(["M", "F"])), disease_duration_years=float(abs(rng.normal(7, 3))) if is_pd else np.nan,
                         medication_state="ON", _z=z))
    df = pd.DataFrame(rows)
    zs = (df["updrs3"] - df["updrs3"].mean()) / df["updrs3"].std()
    zs = zs.fillna(0.0)
    for i, r in df.iterrows():
        raw = simulate_participant(r["participant_id"], float(zs[i]), derive_seed(seed, "eeg", r["participant_id"]), duration)
        np.savez_compressed(out / f"{r['participant_id']}_task-rest_eeg.npz", data=raw.get_data(), ch_names=np.array(raw.ch_names),
                            ch_types=np.array(raw.get_channel_types()), sfreq=raw.info["sfreq"])
    write_tsv(df.drop(columns=["_z"]), out / "participants.tsv")
    return df.drop(columns=["_z"])


def load_synthetic_raw(path) -> mne.io.RawArray:
    z = np.load(path, allow_pickle=False)
    info = mne.create_info(list(map(str, z["ch_names"])), float(z["sfreq"]), list(map(str, z["ch_types"])))
    raw = mne.io.RawArray(z["data"], info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    return raw
