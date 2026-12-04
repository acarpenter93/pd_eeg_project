"""Stage drivers: preprocess (-> PSD cache + QC) and features (-> feature matrices, cohort table)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import encode_covariates
from .config import derived_dir, metadata_dir
from .features import build_feature_tables, epoch_psd
from .preprocess import preprocess_participant
from .utils import derive_seed, read_json, write_json, write_tsv


def preprocess_stage(cfg: dict, variant: str = "standard", limit: int | None = None, participant: str | None = None) -> pd.DataFrame:
    md = metadata_dir(cfg)
    audit = pd.read_csv(md / "participants_audit.tsv", sep="\t")
    inc = audit[audit.included.astype(bool)]
    if participant:
        inc = inc[inc.participant_id == participant]
    if limit:
        inc = inc.head(limit)
    ddir = derived_dir(cfg, variant)
    psd_dir = ddir / "psd"
    psd_dir.mkdir(parents=True, exist_ok=True)
    qc_rows = []
    montage_saved = (psd_dir / "montage.json").exists()
    for _, r in inc.iterrows():
        pid = r.participant_id
        out = psd_dir / f"{pid}.npz"
        paths = json.loads(r.rest_file_paths_json)
        ep, names, qc = preprocess_participant(paths, cfg, variant, seed=derive_seed(cfg["project"]["seed"], "ica", pid))
        row = dict(participant_id=pid, variant=variant, unique_clean_seconds=qc["unique_clean_seconds"], failure=qc["failure"],
                   n_runs=len(qc["runs"]), epochs_retained=int(sum(q.get("epochs_retained", 0) for q in qc["runs"])),
                   bad_channels=json.dumps(sorted({c for q in qc["runs"] for c in q.get("bad_channels", [])})),
                   native_sfreq=qc["runs"][0].get("native_sfreq_hz"), eeg_channel_count=qc["runs"][0].get("eeg_channel_count"))
        psd_clean = None
        if qc["failure"] is None and ep is not None:
            psd, freqs = epoch_psd(ep, cfg["preprocessing"]["target_sfreq_hz"])
            # QC summary (guide 7.2): median over channels of the epoch-averaged clean PSD, V^2/Hz
            psd_clean = (freqs.tolist(), np.median(psd.mean(axis=0), axis=0).tolist())
            extra = {}
            if cfg["extensions"]["neuroscience_constrained"]:
                from .biomarkers import extension_psd

                extra["psd_ext_mean"] = extension_psd(ep, cfg["preprocessing"]["target_sfreq_hz"])
            np.savez_compressed(out, psd=psd, freqs=freqs, channel_names=np.array(names), **extra)
            if not montage_saved:
                pos = qc["runs"][0].get("ch_pos")
                if pos:
                    write_json(psd_dir / "montage.json", {k: v for k, v in pos.items() if k in names})
                    montage_saved = True
        elif out.exists():
            out.unlink()
        # psd_raw (median over channels, first 60 s, before filtering) is kept for the raw-vs-clean QC plots
        slim = [{k: v for k, v in q.items() if k != "ch_pos"} for q in qc["runs"]]
        write_json(md / f"qc_{variant}" / f"{pid}.json", dict(participant_id=pid, failure=qc["failure"], runs=slim, row=row,
                                                              psd_clean=psd_clean))
        qc_rows.append(row)
    return assemble_qc(cfg, variant)


def assemble_qc(cfg: dict, variant: str = "standard") -> pd.DataFrame:
    """Build recordings_qc_<variant>.tsv from per-participant QC JSONs (safe when preprocessing ran as many cluster jobs)."""
    md = metadata_dir(cfg)
    rows = [d["row"] for d in (read_json(f) for f in sorted((md / f"qc_{variant}").glob("*.json"))) if "row" in d]
    qdf = pd.DataFrame(rows)
    write_tsv(qdf, md / f"recordings_qc_{variant}.tsv")
    return qdf


def features_stage(cfg: dict, variant: str = "standard") -> pd.DataFrame:
    md = metadata_dir(cfg)
    ddir = derived_dir(cfg, variant)
    audit = pd.read_csv(md / "participants_audit.tsv", sep="\t")
    qc = assemble_qc(cfg, variant)
    missing = set(audit[audit.included.astype(bool)].participant_id) - set(qc.participant_id)
    if missing:
        raise RuntimeError(f"{len(missing)} included participants have no QC record (run `preprocess` for them): {sorted(missing)[:5]}")
    ok = set(qc[qc.failure.isna()].participant_id)
    audit["variant_included"] = audit.included.astype(bool) & audit.participant_id.isin(ok)
    audit.loc[audit.included.astype(bool) & ~audit.participant_id.isin(ok), "exclusion_reason"] = "preprocessing_qc"
    inc = audit[audit.variant_included].sort_values("participant_id")
    ids = list(inc.participant_id)
    build_feature_tables(ddir / "psd", ids, cfg, ddir)
    if (ddir / "sensor_adjacency.tsv").exists():   # the actual graph is part of the saved metadata (guide 13.4)
        md.mkdir(parents=True, exist_ok=True)
        (md / f"sensor_adjacency_{variant}.tsv").write_text((ddir / "sensor_adjacency.tsv").read_text())
    cov = encode_covariates(inc)
    cohort = pd.DataFrame({"participant_id": ids, "y": inc.target_value.values.astype(float)}).merge(cov, on="participant_id")
    write_tsv(cohort, ddir / "participants.tsv")
    audit_out = audit.drop(columns=["variant_included"])
    audit_out["included"] = audit.variant_included
    write_tsv(audit_out, md / f"participants_audit_final_{variant}.tsv")
    return cohort
