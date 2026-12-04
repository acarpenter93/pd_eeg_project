"""Participant-level nested cross-validation partitions (guide section 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from .utils import derive_seed, hash_ids


def strata_labels(y: np.ndarray, n_splits: int):
    """Target tertiles via qcut (duplicates dropped, no tie-breaking by order). Retry with 2 bins, then None."""
    y = np.asarray(y, float)
    for q in (3, 2):
        try:
            codes = pd.qcut(pd.Series(y), q=q, duplicates="drop", labels=False).to_numpy()
        except ValueError:
            continue
        if np.isnan(codes).any():
            continue
        codes = codes.astype(int)
        if len(np.unique(codes)) >= 2 and np.bincount(codes).min() >= n_splits:
            return codes, f"qcut{q}"
    return None, "unstratified"


def _kfold(n_splits: int, y: np.ndarray, seed: int):
    labels, branch = strata_labels(y, n_splits)
    if labels is None:
        splitter = KFold(n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)))), branch
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), labels)), branch


def make_nested_splits(ids, y, cv: dict, master_seed: int, tag: str = "", n_repeats: int | None = None):
    """Returns manifest with POSITIONAL indices into `ids` plus the id lists.

    Strata (and all fallbacks) are computed from the y passed in -- under a label permutation that is the
    shuffled target. Inner folds recompute strata from the outer-training participants only.
    """
    ids = np.asarray(sorted(map(str, ids)))
    y = np.asarray(y, float)
    n = len(ids)
    assert len(y) == n
    R = n_repeats if n_repeats is not None else cv["outer_repeats"]
    man = dict(ids=ids.tolist(), outer_folds=cv["outer_folds"], inner_folds=cv["inner_folds"], repeats=[], branches=[])
    for r in range(R):
        folds, br = _kfold(cv["outer_folds"], y, derive_seed(master_seed, "outer", tag, r))
        rep = []
        for f, (tr, te) in enumerate(folds):
            inner, br2 = _kfold(cv["inner_folds"], y[tr], derive_seed(master_seed, "inner", tag, r, f))
            rep.append(dict(train=tr.tolist(), test=te.tolist(),
                            inner=[dict(train=tr[a].tolist(), val=tr[b].tolist()) for a, b in inner],
                            train_hash=hash_ids(ids[tr]), test_hash=hash_ids(ids[te]), strat=[br, br2]))
        man["repeats"].append(rep)
    return man


def split_ids_view(man: dict) -> dict:
    """Human-auditable ID lists (split_manifest.json)."""
    ids = np.asarray(man["ids"])
    out = dict(outer_folds=man["outer_folds"], inner_folds=man["inner_folds"], repeats=[])
    for rep in man["repeats"]:
        out["repeats"].append([dict(train=ids[p["train"]].tolist(), test=ids[p["test"]].tolist(),
                                    inner=[dict(train=ids[i["train"]].tolist(), val=ids[i["val"]].tolist()) for i in p["inner"]],
                                    train_hash=p["train_hash"], test_hash=p["test_hash"], strat=p["strat"]) for p in rep])
    return out
