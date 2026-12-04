"""QC figures (guide 7.2 / 8.4): raw-versus-clean PSD and labelled sensor-location / region map.

Examples are chosen by a deterministic, target-blind rule: the first `n_examples` participant IDs (sorted) that passed QC,
plus EVERY participant with a QC failure. Nothing here reads the target.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import derived_dir, metadata_dir, profile
from .utils import read_json, write_json

REGION_COL = {"frontal": "#1b6ca8", "central": "#c46a00", "parietal": "#2a8a4a", "occipital": "#8e3b8e",
              "temporal": "#b00020", None: "#888888"}


def qc_dir(cfg, variant="standard") -> Path:
    return Path("figures") / f"qc_{profile(cfg)}_{variant}"


def select_examples(qc_records: list[dict], n_examples: int = 3) -> list[tuple[str, str]]:
    """[(participant_id, reason)]: first n passing IDs in sorted order + all failures (target-blind)."""
    ok = sorted(r["participant_id"] for r in qc_records if r.get("failure") is None)
    bad = sorted(r["participant_id"] for r in qc_records if r.get("failure") is not None)
    return [(p, "example") for p in ok[:n_examples]] + [(p, "failure") for p in bad]


def _save(fig, out: Path, name: str, data: pd.DataFrame, synthetic: bool):
    if synthetic:
        fig.text(0.5, 0.995, "SYNTHETIC DATA - software verification only", ha="center", va="top", color="#b00020", fontsize=8, weight="bold")
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (out / "data").mkdir(exist_ok=True)
    data.to_csv(out / "data" / f"{name}.csv", index=False)


def psd_plot(rec: dict, out: Path, reason: str, synthetic: bool) -> str:
    pid = rec["participant_id"]
    rows = []
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for k, run in enumerate(rec.get("runs", [])):
        if run.get("psd_raw"):
            f, p = run["psd_raw"]
            ax.semilogy(f, p, color="#999999", lw=1, label=f"raw (run {k}, first 60 s, unfiltered)")
            rows += [dict(kind="raw", run=k, freq_hz=a, psd_v2_per_hz=b) for a, b in zip(f, p)]
    if rec.get("psd_clean"):
        f, p = rec["psd_clean"]
        ax.semilogy(f, p, color="#1b6ca8", lw=1.5, label="clean (retained epochs, CAR)")
        rows += [dict(kind="clean", run=-1, freq_hz=a, psd_v2_per_hz=b) for a, b in zip(f, p)]
    if not rows:
        plt.close(fig)
        return "skipped: no PSD stored"
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("PSD, median over channels (V$^2$/Hz)")
    title = f"{pid} ({reason})"
    if rec.get("failure"):
        title += f"\nfailure: {str(rec['failure'])[:80]}"
    ax.set_title(title, fontsize=8); ax.legend(frameon=False, fontsize=6)
    _save(fig, out, f"psd_raw_vs_clean_{pid}", pd.DataFrame(rows), synthetic)
    return "done"


def azimuthal_projection(pos: np.ndarray) -> np.ndarray:
    """Azimuthal-equidistant projection about the fitted sphere's vertex (top view; nose = +y)."""
    from .features import _fit_sphere_center

    v = pos - _fit_sphere_center(pos)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    theta = np.arccos(np.clip(v[:, 2], -1, 1))
    phi = np.arctan2(v[:, 1], v[:, 0])
    return np.c_[theta * np.cos(phi), theta * np.sin(phi)]


def sensor_plot(cfg, variant: str, out: Path, synthetic: bool) -> str:
    d = derived_dir(cfg, variant)
    reg_f, mont_f = d / "region_assignment.tsv", d / "psd" / "montage.json"
    if not (reg_f.exists() and mont_f.exists()):
        return "skipped: run `features` first (needs region_assignment.tsv and montage.json)"
    reg = pd.read_csv(reg_f, sep="\t")
    pos = json.loads(mont_f.read_text())
    reg = reg[reg.channel.isin(pos)].reset_index(drop=True)
    xy = azimuthal_projection(np.array([pos[c] for c in reg.channel], float))
    data = reg.assign(x_proj=xy[:, 0], y_proj=xy[:, 1])
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    adj_f = d / "sensor_adjacency.tsv"
    if adj_f.exists():
        adj = pd.read_csv(adj_f, sep="\t")
        idx = {c: i for i, c in enumerate(reg.channel)}
        for a, b in zip(adj.channel_a, adj.channel_b):
            if a in idx and b in idx:
                ax.plot(xy[[idx[a], idx[b]], 0], xy[[idx[a], idx[b]], 1], color="#dddddd", lw=0.6, zorder=0)
    for r, g in data.groupby(data.region.fillna("unresolved"), dropna=False):
        ax.scatter(g.x_proj, g.y_proj, s=70, color=REGION_COL.get(r if r != "unresolved" else None, "#888888"), label=r, zorder=2)
    for _, row in data.iterrows():
        ax.text(row.x_proj, row.y_proj, row.channel, fontsize=5, ha="center", va="center", color="white", zorder=3,
                weight="bold" if row.method == "standard_label" else "normal")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("sensor locations by region (top view, nose up)\nbold = standard-label anchor, normal = geometry; grey lines = adjacency graph", fontsize=7)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    _save(fig, out, "sensor_regions", data, synthetic)
    return "done"


def make_qc_plots(cfg, variant: str = "standard", n_examples: int = 3) -> dict:
    out = qc_dir(cfg, variant)
    out.mkdir(parents=True, exist_ok=True)
    synthetic = profile(cfg) == "synthetic_smoke"
    recs = [read_json(f) for f in sorted((metadata_dir(cfg) / f"qc_{variant}").glob("*.json"))]
    status = {}
    by_id = {r["participant_id"]: r for r in recs}
    for pid, reason in select_examples(recs, n_examples):
        try:
            status[f"psd_{pid}"] = psd_plot(by_id[pid], out, reason, synthetic)
        except Exception as e:  # never silently missing
            status[f"psd_{pid}"] = f"FAILED: {type(e).__name__}: {e}"
            plt.close("all")
    try:
        status["sensor_regions"] = sensor_plot(cfg, variant, out, synthetic)
    except Exception as e:
        status["sensor_regions"] = f"FAILED: {type(e).__name__}: {e}"
        plt.close("all")
    write_json(out / "qc_plot_status.json", status)
    return status
