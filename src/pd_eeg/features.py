"""PSD, band power, scalp-region assignment and the three feature matrices (guide section 8)."""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

REGIONS = ["frontal", "central", "parietal", "occipital", "temporal"]
# Standard-name anchors (guide 8.4). Frozen before any target association is seen.
STANDARD_REGION_ANCHORS = {
    "frontal": ["Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["FC1", "FCz", "FC2", "C3", "Cz", "C4", "CP1", "CPz", "CP2"],
    "parietal": ["P3", "Pz", "P4", "P7", "P8"],
    "occipital": ["PO3", "POz", "PO4", "O1", "Oz", "O2"],
    "temporal": ["FT7", "FT8", "T7", "T8", "TP7", "TP8"],
}
_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # classic -> modern 10-10 names
LOG_FLOOR = 1e-30


# ------------------------------------------------------------------ PSD and power
def epoch_psd(epochs_volts: np.ndarray, sfreq: float = 250.0):
    """Welch PSD with all arguments explicit (S6). Returns (psd [n_ep,C,F] V^2/Hz, freqs)."""
    psd, freqs = mne.time_frequency.psd_array_welch(
        epochs_volts, sfreq=sfreq, fmin=1.0, fmax=45.0, n_fft=500, n_per_seg=500, n_overlap=250,
        window="hann", average="mean", remove_dc=True, verbose=False)
    return psd, freqs


def integrate_band(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Trapezoid integral over [lo, hi] along the last axis; interpolates PSD at exact band edges."""
    inside = (freqs > lo) & (freqs < hi)
    grid = np.concatenate([[lo], freqs[inside], [hi]])
    flat = psd.reshape(-1, psd.shape[-1])
    vals = np.stack([np.interp(grid, freqs, row) for row in flat])
    out = np.trapezoid(vals, grid, axis=1)
    return out.reshape(psd.shape[:-1])


def band_features(psd, freqs, bands: dict) -> dict:
    """psd [..., F] -> {band: (logabs, rel)} each shaped psd.shape[:-1]. Relative uses the 1-45 Hz integral."""
    if not (np.isfinite(psd).all() and (psd >= 0).all()):
        raise ValueError("PSD must be finite and nonnegative")
    lo_all = min(b[0] for b in bands.values())
    hi_all = max(b[1] for b in bands.values())
    total = integrate_band(psd, freqs, lo_all, hi_all)
    if not (total > 0).all():
        raise ValueError("non-positive total power")
    out = {}
    for name, (lo, hi) in bands.items():
        pb = integrate_band(psd, freqs, lo, hi)
        out[name] = (np.log10(np.maximum(pb, LOG_FLOOR)), pb / total, bool((pb < LOG_FLOOR).any()))
    return out


# ------------------------------------------------------------------ regions
def _fit_sphere_center(pos: np.ndarray) -> np.ndarray:
    A = np.c_[2 * pos, np.ones(len(pos))]
    b = (pos ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:3]


def assign_regions(ch_names: list[str], ch_pos: dict | None):
    """Return DataFrame(channel, region, method, anchor, angle_deg). Never infers anatomy from label prefixes
    such as 'E'. Unresolvable channels get region=None (region claims then unavailable)."""
    std = {}
    for r, names in STANDARD_REGION_ANCHORS.items():
        for n in names:
            std[n.lower()] = r
    rows, need_geo = [], []
    for ch in ch_names:
        key = _ALIASES.get(ch, ch).lower()
        if key in std:
            rows.append(dict(channel=ch, region=std[key], method="standard_label", anchor=_ALIASES.get(ch, ch), angle_deg=0.0))
        else:
            need_geo.append(ch)
            rows.append(None)
    if need_geo and ch_pos:
        m = mne.channels.make_standard_montage("standard_1005")
        apos = m.get_positions()["ch_pos"]
        anchors = [(r, a, apos[a]) for r, ns in STANDARD_REGION_ANCHORS.items() for a in ns if a in apos]
        A = np.array([x[2] for x in anchors])
        A = A - _fit_sphere_center(A)
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        known = [c for c in ch_names if c in ch_pos]
        P = np.array([ch_pos[c] for c in known])
        if len(P) >= 8:
            P = P - _fit_sphere_center(P)
            P /= np.linalg.norm(P, axis=1, keepdims=True)
            geo = {}
            for c, v in zip(known, P):
                cosv = A @ v
                j = int(np.argmax(cosv))
                geo[c] = dict(channel=c, region=anchors[j][0], method="geometry", anchor=anchors[j][1],
                              angle_deg=float(np.degrees(np.arccos(np.clip(cosv[j], -1, 1)))))
            rows = [r if r is not None else geo.get(ch_names[i]) for i, r in enumerate(rows)]
    rows = [r if r is not None else dict(channel=ch_names[i], region=None, method="unresolved", anchor=None, angle_deg=np.nan)
            for i, r in enumerate(rows)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ sensor adjacency (guide 13.4)
def sensor_adjacency(ch_names: list[str], ch_pos: dict | None, k: int) -> pd.DataFrame:
    """Symmetric k-nearest-neighbour graph from the recorded 3-D electrode positions (Euclidean distance).

    An edge a-b exists if b is among the k nearest sensors of a OR a is among the k nearest of b. Never uses channel
    numbering. Returns columns channel_a, channel_b (in channel order), distance_m. Empty if positions are unavailable."""
    cols = ["channel_a", "channel_b", "distance_m"]
    if not ch_pos:
        return pd.DataFrame(columns=cols)
    known = [c for c in ch_names if c in ch_pos and np.isfinite(ch_pos[c]).all()]
    missing = [c for c in ch_names if c not in known]
    if missing:
        raise RuntimeError(f"sensor adjacency: no valid position for {missing}; cannot build a montage graph")
    if k < 1 or k >= len(known):
        raise ValueError(f"adjacency k={k} must be in [1, n_channels-1]")
    P = np.array([ch_pos[c] for c in known], float)
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]
    A = np.zeros(D.shape, bool)
    A[np.repeat(np.arange(len(known)), k), nn.ravel()] = True
    A |= A.T
    i, j = np.nonzero(np.triu(A, 1))
    return pd.DataFrame({"channel_a": [known[x] for x in i], "channel_b": [known[x] for x in j], "distance_m": D[i, j]}, columns=cols)


def neighbour_set(adj: pd.DataFrame) -> set:
    return {frozenset(p) for p in zip(adj.channel_a, adj.channel_b)}


# ------------------------------------------------------------------ participant features
def participant_feature_vectors(psd: np.ndarray, freqs: np.ndarray, ch_names: list[str], region_of: dict, bands: dict):
    """psd [n_ep, C, F] -> dict(matrix -> {feature_id: value}) with median over epochs (one row per participant)."""
    n_ep, C, F = psd.shape
    out = {"channel": {}, "region": {}, "band": {}}
    flags = dict(floored=False)
    bf = band_features(psd, freqs, bands)  # channel level
    for b, (lg, rel, fl) in bf.items():
        flags["floored"] |= fl
        med_lg, med_rel = np.median(lg, axis=0), np.median(rel, axis=0)
        for i, ch in enumerate(ch_names):
            out["channel"][f"eeg__{ch}__{b}__logabs"] = med_lg[i]
            out["channel"][f"eeg__{ch}__{b}__rel"] = med_rel[i]
    for reg in REGIONS:
        idx = [i for i, c in enumerate(ch_names) if region_of.get(c) == reg]
        if not idx:
            continue
        rp = np.median(psd[:, idx, :], axis=1)  # median RAW PSD across region channels, per epoch
        rf = band_features(rp, freqs, bands)
        for b, (lg, rel, fl) in rf.items():
            out["region"][f"eeg__{reg}__{b}__logabs"] = np.median(lg)
            out["region"][f"eeg__{reg}__{b}__rel"] = np.median(rel)
    gp = np.median(psd, axis=1)
    gf = band_features(gp, freqs, bands)
    for b, (lg, rel, fl) in gf.items():
        out["band"][f"eeg__global__{b}__logabs"] = np.median(lg)
        out["band"][f"eeg__global__{b}__rel"] = np.median(rel)
    return out, flags


def feature_metadata(ids: list[str], region_of: dict) -> pd.DataFrame:
    rows = []
    for fid in ids:
        _, unit, band, rep = fid.split("__")
        is_reg = unit in REGIONS
        is_glob = unit == "global"
        rows.append(dict(feature_id=fid, representation="log10_absolute" if rep == "logabs" else "relative",
                         channel=None if (is_reg or is_glob) else unit,
                         region=unit if is_reg else ("global" if is_glob else region_of.get(unit)),
                         band=band, units="log10(V^2)" if rep == "logabs" else "fraction", extraction_version="1"))
    return pd.DataFrame(rows)


def build_feature_tables(psd_dir: Path, participants: list[str], cfg: dict, out_dir: Path):
    """Read cached PSDs; write features_{channel,region,band}.parquet, feature_metadata, region map."""
    from .utils import write_parquet, write_tsv, write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    bands = {k: tuple(v) for k, v in cfg["features"]["bands"].items()}
    cache = {}
    for pid in participants:
        z = np.load(psd_dir / f"{pid}.npz", allow_pickle=False)
        cache[pid] = (z["psd"], z["freqs"], list(map(str, z["channel_names"])))
    chsets = {tuple(v[2]) for v in cache.values()}
    if len(chsets) != 1:
        raise RuntimeError("Participants have different channel schemas; define a documented common scalp-channel set "
                           "(data.scalp_channel_pattern) before channel-level analysis. Found %d schemas." % len(chsets))
    ch_names = list(next(iter(chsets)))
    pos = json.loads((psd_dir / "montage.json").read_text()) if (psd_dir / "montage.json").exists() else None
    reg = assign_regions(ch_names, pos)
    write_tsv(reg, out_dir / "region_assignment.tsv")
    region_of = dict(zip(reg["channel"], reg["region"]))
    missing = [r for r in REGIONS if r not in set(reg["region"].dropna())]
    if missing:
        raise RuntimeError(f"regions without any valid channel: {missing}; region-level claims unavailable")
    adj = sensor_adjacency(ch_names, pos, int(cfg["features"]["sensor_adjacency"]["k"]))
    write_tsv(adj, out_dir / "sensor_adjacency.tsv")
    rows = {"channel": [], "region": [], "band": []}
    floored = False
    for pid in participants:
        psd, freqs, _ = cache[pid]
        vec, fl = participant_feature_vectors(psd, freqs, ch_names, region_of, bands)
        floored |= fl["floored"]
        for m in rows:
            rows[m].append({"participant_id": pid, **vec[m]})
    meta_all = []
    for m, r in rows.items():
        df = pd.DataFrame(r).sort_values("participant_id").reset_index(drop=True)
        cols = ["participant_id"] + sorted(c for c in df.columns if c != "participant_id")
        df = df[cols]
        write_parquet(df, out_dir / f"features_{m}.parquet")
        md = feature_metadata(cols[1:], region_of)
        md.insert(0, "matrix", m)
        meta_all.append(md)
    write_tsv(pd.concat(meta_all), out_dir / "feature_metadata.tsv")
    write_tsv(pd.DataFrame({"channel_order": ch_names}), out_dir / "channel_order.tsv")
    write_json(out_dir / "feature_build_info.json", dict(n_participants=len(participants), n_channels=len(ch_names), underflow_floored=floored))
    return ch_names
