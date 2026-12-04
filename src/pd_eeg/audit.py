"""Dataset inventory, clinical join, target resolution (guide section 6).

Nothing about the real dataset is hard-coded. Column semantics come from configs/core.yaml (resolved by a human
after `pd_eeg discover`); unresolved (null) semantics BLOCK the real-data stages.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import metadata_dir, derived_dir, real_data_blockers, profile
from .utils import write_json, write_tsv, file_sha256

EEG_EXT = (".set", ".edf", ".bdf", ".vhdr", ".fif", ".mff", ".npz", ".cnt", ".gdf")


def discover(cfg: dict) -> str:
    """Print a structural overview so the researcher can fill the null fields in the config."""
    root = Path(cfg["data"]["raw_root"])
    lines = [f"# Dataset discovery for {root}", ""]
    if not root.exists():
        return "\n".join(lines + [f"raw_root {root} does not exist. Acquire the data first (scripts/download_data.sh)."])
    for name in ["README.md", "README", "dataset_description.json", "participants.tsv", "participants.json"]:
        p = root / name
        lines.append(f"- {name}: {'present' if p.exists() else 'MISSING'}")
    for tsv in sorted(list(root.glob("participants.tsv")) + list(root.glob("sourcedata/**/*.tsv"))):
        try:
            df = pd.read_csv(tsv, sep="\t", nrows=5)
            lines += ["", f"## {tsv.relative_to(root)}", "columns: " + ", ".join(map(str, df.columns)), "```", df.to_string(), "```"]
        except Exception as e:
            lines.append(f"(could not read {tsv}: {e})")
    for jf in sorted(root.glob("**/participants.json"))[:1] + sorted(root.glob("sourcedata/**/*.json"))[:5]:
        lines += ["", f"## data dictionary {jf.relative_to(root)}", "```", jf.read_text()[:3000], "```"]
    rec = list(find_recordings(cfg))
    lines += ["", f"## Recordings matching task '{cfg['data']['task']}': {len(rec)}"] + [f"- {r}" for r in map(str, rec[:10])]
    return "\n".join(lines)


def find_recordings(cfg: dict):
    root = Path(cfg["data"]["raw_root"])
    task = cfg["data"]["task"]
    for p in sorted(root.glob("sub-*/**/*")):
        if p.suffix in EEG_EXT and re.search(rf"task-{task}", p.name) and "_eeg" in p.name:
            yield p
    for p in sorted(root.glob("sub-*_task-*_eeg.npz")):  # synthetic layout
        if re.search(rf"task-{task}", p.name):
            yield p


def _pid(path: Path) -> str:
    m = re.match(r"(sub-[A-Za-z0-9]+)", path.name)
    return m.group(1) if m else path.parent.name


def _session(path: Path):
    m = re.search(r"ses-([A-Za-z0-9]+)", str(path))
    return m.group(1) if m else None


def _norm_visit(v):
    s = str(v).lower().replace("ses-", "").strip()
    return s.lstrip("0") or "0"


_TO_YEARS = {None: 1.0, "years": 1.0, "months": 1.0 / 12.0}


def convert_covariate(key: str, value, unit: str | None):
    """Convert a documented covariate to the unit its key names (only *_years keys are numeric-converted)."""
    if not key.endswith("_years"):
        return value
    if unit not in _TO_YEARS:
        raise ValueError(f"unsupported unit '{unit}' for covariate {key}")
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(v) * _TO_YEARS[unit] if pd.notna(v) else np.nan


def run_audit(cfg: dict) -> dict:
    blockers = real_data_blockers(cfg)
    if blockers:
        raise RuntimeError("Unresolved dataset semantics block the audit: " + ", ".join(blockers)
                           + ". Run `python -m pd_eeg discover`, resolve them from the documentation, and fill configs/core.yaml.")
    d = cfg["data"]
    root = Path(d["raw_root"])
    md = metadata_dir(cfg)
    md.mkdir(parents=True, exist_ok=True)
    clin_path = root / (d.get("clinical_table") or "participants.tsv")
    clin = pd.read_csv(clin_path, sep="\t")
    keys = d.get("clinical_join_keys") or {"participant": "participant_id", "visit": None}
    kp, kv = keys["participant"], keys.get("visit")
    for col in [kp, d["group_column"], d["target_column"]] + ([kv] if kv else []):
        if col not in clin.columns:
            raise RuntimeError(f"column '{col}' not in {clin_path}; columns: {list(clin.columns)}")
    clin = clin.copy()
    clin["_pid"] = clin[kp].astype(str)
    if not clin["_pid"].str.startswith("sub-").all():
        clin["_pid"] = "sub-" + clin["_pid"].str.replace("sub-", "", regex=False)
    # participants.tsv for group (may be a different file than the clinical table)
    part = pd.read_csv(root / "participants.tsv", sep="\t")
    part["_pid"] = part["participant_id"].astype(str)
    gcol_in_part = d["group_column"] in part.columns
    grp = part.set_index("_pid")[d["group_column"]] if gcol_in_part else clin.drop_duplicates("_pid").set_index("_pid")[d["group_column"]]

    recs = {}
    for p in find_recordings(cfg):
        recs.setdefault(_pid(p), []).append(p)
    rec_rows = [dict(participant_id=pid, path=p.as_posix(), session=_session(p), bytes=p.stat().st_size,
                     sha256=file_sha256(p) if p.stat().st_size < 50e6 else None) for pid, ps in recs.items() for p in ps]
    write_tsv(pd.DataFrame(rec_rows), md / "recordings_audit.tsv")

    cov_cols = {k: v for k, v in (d.get("covariate_columns") or {}).items() if v}
    rows, join_issues = [], []
    all_ids = sorted(set(part["_pid"]) | set(clin["_pid"]) | set(recs))
    tmin, tmax = (d.get("target_range") or [None, None])
    for pid in all_ids:
        r = dict(participant_id=pid, diagnosis=grp.get(pid, None), selected_visit=None, rest_file_paths_json="[]",
                 target_value=np.nan, target_instrument=d["target_instrument"], target_source_path=clin_path.as_posix(),
                 target_source_column=d["target_column"], target_visit=None, medication_state=None, age_years=np.nan,
                 sex=None, disease_duration_years=np.nan, raw_duration_seconds=np.nan, raw_sfreq_hz=np.nan,
                 raw_channel_count=np.nan, eeg_channel_count=np.nan, montage_source=d.get("montage_name") or "recording",
                 units_verified=False, score_timing_verified=False, included=False, exclusion_reason=None)
        if str(r["diagnosis"]) != str(d["pd_group_value"]):
            r["exclusion_reason"] = "not_PD"
            rows.append(r); continue
        if pid not in recs:
            r["exclusion_reason"] = "no_rest_recording"
            rows.append(r); continue
        sub = clin[clin["_pid"] == pid]
        sub = sub[pd.to_numeric(sub[d["target_column"]], errors="coerce").notna()]
        if sub.empty:
            r["exclusion_reason"] = "missing_target"
            rows.append(r); continue
        sess = sorted({_session(p) for p in recs[pid]}, key=lambda s: (s is None, str(s)))
        if kv:
            sub = sub.assign(_v=sub[kv].map(_norm_visit))
            cand = [(s, sub[sub["_v"] == _norm_visit(s)]) for s in sess if s is not None]
            cand = [(s, g) for s, g in cand if len(g) >= 1]
            if not cand:
                r["exclusion_reason"] = "no_concurrent_target_for_any_eeg_session (timing ambiguous)"
                rows.append(r); continue
            s, g = cand[0]  # earliest visit with concurrent valid target (sessions sorted)
            if len(g) != 1:
                r["exclusion_reason"] = "many_to_many_clinical_join"
                join_issues.append(pid); rows.append(r); continue
            row = g.iloc[0]
            files = [p for p in recs[pid] if _session(p) == s]
            r["selected_visit"] = r["target_visit"] = s
        else:
            if len(sub) != 1 or len(sess) > 1:
                r["exclusion_reason"] = "ambiguous_visit_mapping (multiple clinical rows or sessions, no visit key)"
                join_issues.append(pid); rows.append(r); continue
            row = sub.iloc[0]
            files = recs[pid]
        val = float(pd.to_numeric(row[d["target_column"]]))
        if (tmin is not None and val < tmin) or (tmax is not None and val > tmax):
            r["exclusion_reason"] = f"target_out_of_documented_range ({val})  -- investigate, do not clip"
            r["target_value"] = val
            rows.append(r); continue
        r.update(target_value=val, rest_file_paths_json=json.dumps(sorted(p.as_posix() for p in files)), included=True)
        r["score_timing_verified"] = bool(kv)
        if d.get("medication_state_column") and d["medication_state_column"] in row.index:
            r["medication_state"] = row[d["medication_state_column"]]
        units = d.get("covariate_units") or {}
        for k, col in cov_cols.items():
            if col in row.index:
                v = row[col]
            elif col in part.columns:
                v = part.set_index("_pid").loc[pid, col]
            else:
                continue
            r[k] = convert_covariate(k, v, units.get(k))
        rows.append(r)
    audit = pd.DataFrame(rows)
    write_tsv(audit, md / "participants_audit.tsv")
    inc = audit[audit.included]
    report = dict(n_inventoried=int(len(audit)), n_pd=int((audit.diagnosis.astype(str) == str(d["pd_group_value"])).sum()),
                  n_included_pre_qc=int(len(inc)), exclusion_counts=audit.exclusion_reason.value_counts(dropna=True).to_dict(),
                  join_issues=join_issues, target_summary=inc.target_value.describe().to_dict(),
                  medication_state_counts=inc.medication_state.value_counts(dropna=False).to_dict(),
                  missing_covariates={c: int(inc[c].isna().sum()) for c in ["age_years", "sex", "disease_duration_years"]})
    write_json(md / "clinical_join_report.json", report)
    N = len(inc)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_audit.md").write_text(
        f"# Data audit ({profile(cfg)})\n\n```json\n{json.dumps(report, indent=2, default=str)}\n```\n\n"
        f"Sample-size branch: {'N>=30 (5x10x5)' if N >= 30 else '15<=N<30 (3x10x3, exploratory)' if N >= 15 else 'N<15 (comparative modeling unsupported)'}\n")
    return report


def sample_branch(n: int, cfg: dict) -> dict:
    """Section 6.5: operational CV branches. Returns the effective cv config."""
    cv = dict(cfg["cv"])
    if n >= 30 or profile(cfg) == "synthetic_smoke":
        return cv
    if n >= 15:
        cv.update(outer_folds=3, inner_folds=3)
        return cv
    raise RuntimeError("N < 15: comparative real-data modeling is unsupported by this protocol")


def encode_covariates(audit_inc: pd.DataFrame) -> pd.DataFrame:
    """Label-blind numeric covariate table. Category levels come from the audited cohort (schema, not outcome)."""
    out = pd.DataFrame({"participant_id": audit_inc.participant_id.values})
    out["cov__age_years"] = pd.to_numeric(audit_inc.age_years, errors="coerce").values
    out["cov__disease_duration_years"] = pd.to_numeric(audit_inc.disease_duration_years, errors="coerce").values
    for col in ["sex", "medication_state"]:
        s = audit_inc[col].astype("object").where(audit_inc[col].notna(), None)
        levels = sorted({str(v) for v in s if v is not None})
        for lv in levels[1:] if len(levels) > 1 else []:  # drop first level (reference)
            out[f"cov__{col}={lv}"] = [np.nan if v is None else float(str(v) == lv) for v in s]
    return out.loc[:, ["participant_id"] + [c for c in out.columns[1:] if out[c].notna().any()]]
