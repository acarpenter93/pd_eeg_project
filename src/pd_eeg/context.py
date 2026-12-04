"""Analysis context: aligned feature matrices, covariates, target, explanation groups."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import derived_dir


@dataclass
class Ctx:
    cfg: dict
    master: int
    variant: str
    ids: np.ndarray
    y: np.ndarray
    mats: dict            # matrix -> (X ndarray, feature_ids list)
    meta: pd.DataFrame    # feature metadata (matrix, feature_id, representation, channel, region, band)
    cov: np.ndarray | None
    cov_names: list
    extras: dict = field(default_factory=dict)  # optional extra matrices (e.g. biomarkers)

    @property
    def n(self):
        return len(self.ids)

    def matrix(self, name: str):
        """Returns (X, names, cov_mask). Names: channel|region|band|covariates|channel_cov|... (+extras)."""
        if name in self.mats:
            X, nm = self.mats[name]
            return X, nm, np.zeros(X.shape[1], bool)
        if name == "covariates":
            if self.cov is None:
                raise KeyError("no covariates available")
            return self.cov, self.cov_names, np.ones(self.cov.shape[1], bool)
        if name in self.extras:
            X, nm = self.extras[name]
            return X, nm, np.array([n.startswith("bio__") for n in nm])  # biomarker columns get missing flags
        if name.endswith("_cov"):
            X, nm, m0 = self.matrix(name[:-4])
            if self.cov is None:
                raise KeyError("no covariates available")
            return (np.hstack([X, self.cov]), nm + self.cov_names, np.r_[m0, np.ones(self.cov.shape[1], bool)])
        raise KeyError(name)

    def groups(self, matrix: str, level: str) -> dict:
        """{group_id: [column indices]} for a trained matrix and explanation level (EEG columns only)."""
        _, names, _ = self.matrix(matrix)
        if matrix in self.extras or matrix.replace("_cov", "") in self.extras:
            out = {}
            for i, n in enumerate(names):
                if n.startswith("bio__"):
                    out[n] = [i]
                elif n.startswith("eeg__"):
                    out.setdefault("other_EEG", []).append(i)
            return out
        base = matrix.split("_cov")[0]
        md = self.meta[self.meta.matrix == base].set_index("feature_id")
        pos = {n: i for i, n in enumerate(names)}
        out: dict = {}
        for fid, row in md.iterrows():
            if fid not in pos:
                continue
            if level == "atomic":
                key = fid
            elif level == "channel":
                key = row["channel"]
            elif level == "region":
                key = row["region"]
            elif level == "band":
                key = row["band"]
            else:
                raise ValueError(level)
            if key is None or (isinstance(key, float) and np.isnan(key)):
                continue
            out.setdefault(str(key), []).append(pos[fid])
        return out

    def levels(self, matrix: str) -> list[str]:
        e = self.cfg["explanations"]
        if matrix in self.extras:
            return ["biomarker"]
        if matrix == "channel":
            return list(e["levels_channel"]) + (["atomic"] if e["atomic_permutation"] else [])
        if matrix == "region":
            return ["atomic", "region", "band"]
        if matrix == "band":
            return ["band"]
        return []


def load_context(cfg: dict, variant: str = "standard", restrict_ids=None, y_override=None) -> Ctx:
    d = derived_dir(cfg, variant)
    coh = pd.read_csv(d / "participants.tsv", sep="\t").sort_values("participant_id").reset_index(drop=True)
    if restrict_ids is not None:
        coh = coh[coh.participant_id.isin(set(restrict_ids))].reset_index(drop=True)
    ids = coh.participant_id.astype(str).to_numpy()
    y = coh["y"].to_numpy(float)
    if y_override is not None:
        y = np.asarray(y_override, float)
    meta = pd.read_csv(d / "feature_metadata.tsv", sep="\t")
    mats = {}
    for m in ["channel", "region", "band"]:
        df = pd.read_parquet(d / f"features_{m}.parquet").set_index("participant_id").loc[ids]
        mats[m] = (df.to_numpy(float), list(df.columns))
    covcols = [c for c in coh.columns if c.startswith("cov__")]
    cov = coh[covcols].to_numpy(float) if covcols else None
    return Ctx(cfg, cfg["project"]["seed"], variant, ids, y, mats, meta, cov, covcols)
