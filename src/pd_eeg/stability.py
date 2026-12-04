"""Agreement, spread, importance categories, H4 containment, substitute pairs (guide sections 13-14).

All set-level statistics are computed WITHIN one outer partition; different partitions are never pooled into one set.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ------------------------------------------------------------------ primitives (unit-tested)
def important_flags(imp: np.ndarray, se: np.ndarray, mean_base_mae: float, frac: float, z: float = 1.645) -> np.ndarray:
    """important = importance >= frac*mean-baseline MAE  AND  importance - z*SE > 0  (practical + Monte-Carlo stability)."""
    imp, se = np.asarray(imp, float), np.asarray(se, float)
    return (imp >= frac * mean_base_mae) & (imp - z * se > 0)


def top_set(vec: np.ndarray, k: int) -> frozenset:
    """Strictly positive entries only; rank by value, ties by stable group index. May be empty."""
    vec = np.asarray(vec, float)
    pos = np.where(vec > 0)[0]
    if len(pos) == 0:
        return frozenset()
    order = sorted(pos, key=lambda i: (-vec[i], i))
    return frozenset(order[:k])


def jaccard(a: frozenset, b: frozenset) -> float:
    """Empty-empty undefined (nan); empty-nonempty 0."""
    if not a and not b:
        return float("nan")
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def spearman_safe(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")  # constant vectors -> undefined, never 1
    return float(spearmanr(a, b)[0])


@lru_cache(maxsize=4096)
def random_jaccard(d: int, k1: int, k2: int, sims: int, seed: int = 0) -> float:
    """Expected Jaccard of independent uniformly random subsets of sizes k1,k2 out of d groups (simulated)."""
    if k1 == 0 or k2 == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    a = np.argsort(rng.random((sims, d)), axis=1)[:, :k1]
    b = np.argsort(rng.random((sims, d)), axis=1)[:, :k2]
    ma = np.zeros((sims, d), bool); mb = np.zeros((sims, d), bool)
    np.put_along_axis(ma, a, True, 1); np.put_along_axis(mb, b, True, 1)
    inter = (ma & mb).sum(1); union = (ma | mb).sum(1)
    return float((inter / union).mean())


def adjusted_jaccard(j_obs: float, j_rand: float) -> float:
    if not np.isfinite(j_obs) or not np.isfinite(j_rand) or j_rand >= 1:
        return float("nan")
    return (j_obs - j_rand) / (1 - j_rand)


def group_k(d: int, atomic: bool = False) -> int:
    return 10 if atomic and d >= 10 else min(10, max(1, math.ceil(0.2 * d)))


def pairwise_agreement(M: np.ndarray, k: int, max_pairs: int, sims: int, seed: int) -> dict:
    """M [models, groups] signed importances. Vectorised over all model pairs; pairs sampled (fixed seed) if > max_pairs."""
    from scipy.stats import rankdata

    n, d = M.shape
    out = dict(n_models=n, d=d, k=k, J_obs=np.nan, J_rand=np.nan, J_adj=np.nan, valid_pair_frac=np.nan,
               spearman_mean=np.nan, frac_models_with_positive=float(np.mean((M > 0).any(1))) if n else np.nan,
               mean_positive_groups=float((M > 0).sum(1).mean()) if n else np.nan, n_pairs=0)
    if n < 2:
        return out
    T = np.zeros((n, d), bool)
    for i in range(n):
        T[i, list(top_set(M[i], k))] = True
    sz = T.sum(1)
    Tf = T.astype(float)
    inter = Tf @ Tf.T
    union = sz[:, None] + sz[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(union > 0, inter / union, np.nan)
    J = np.where((sz[:, None] == 0) ^ (sz[None, :] == 0), 0.0, J)       # empty-nonempty -> 0 ; empty-empty -> nan
    R = rankdata(M, axis=1)
    const = np.ptp(M, axis=1) == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        S = np.corrcoef(R)
    S[const, :] = np.nan; S[:, const] = np.nan
    iu = np.triu_indices(n, 1)
    if len(iu[0]) > max_pairs:
        sel = np.random.default_rng(seed).choice(len(iu[0]), max_pairs, replace=False)
        iu = (iu[0][sel], iu[1][sel])
    js, sp = J[iu], S[iu]
    valid = np.isfinite(js)
    out.update(n_pairs=len(js), valid_pair_frac=float(valid.mean()), spearman_mean=float(np.nanmean(sp)) if np.isfinite(sp).any() else np.nan)
    if valid.any():
        out["J_obs"] = float(js[valid].mean())
        k1, k2 = sz[iu[0]], sz[iu[1]]
        jr = np.full(len(js), np.nan)
        for a, b in {(int(x), int(y)) for x, y in zip(k1[valid], k2[valid]) if x > 0 and y > 0}:
            m = valid & (k1 == a) & (k2 == b)
            jr[m] = random_jaccard(d, a, b, sims, 0)
        both = valid & np.isfinite(jr)
        if both.any():
            out["J_rand"] = float(jr[both].mean())
            out["J_adj"] = adjusted_jaccard(float(js[both].mean()), out["J_rand"])
    return out


def spread_summary(M: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(dict(min=M.min(0), p05=np.percentile(M, 5, axis=0), median=np.median(M, axis=0),
                             p95=np.percentile(M, 95, axis=0), max=M.max(0), range_width=M.max(0) - M.min(0)))


def categorize(freq: float, n_models: int) -> str:
    if n_models < 1 or not np.isfinite(freq):
        return "unresolved"
    if freq >= 0.90:
        return "core"
    if freq == 0:
        return "never_detected"
    return "variable"


# ------------------------------------------------------------------ H4
def h4_coverage(en: np.ndarray, mlp: np.ndarray, mean_base_mae: float, pct: tuple | None = None) -> dict:
    """en [nEN,G], mlp [nMLP,G]. Coordinate coverage (fraction of groups inside) is NOT all-coordinate containment."""
    if len(en) == 0 or len(mlp) == 0:
        return dict(evaluable=False)
    lo, hi = (en.min(0), en.max(0)) if pct is None else (np.percentile(en, pct[0], axis=0), np.percentile(en, pct[1], axis=0))
    inside = (mlp >= lo - 1e-12) & (mlp <= hi + 1e-12)
    dist = np.where(mlp < lo, lo - mlp, np.where(mlp > hi, mlp - hi, 0.0))
    return dict(evaluable=True, coverage=inside.mean(1), containment=inside.all(1),
                distance=dist.mean(1) / mean_base_mae if mean_base_mae > 0 else np.full(len(mlp), np.nan),
                degenerate_interval=bool(len(en) == 1 or np.allclose(hi, lo)), n_en=len(en), n_mlp=len(mlp))


# ------------------------------------------------------------------ substitutes (13.4)
def substitute_pairs(sel: np.ndarray, corr: np.ndarray, names: list[str], thr: float = 0.80) -> pd.DataFrame:
    """sel [models, p] bool (feature used/important); corr [p,p] Spearman computed on OUTER-TRAINING data only."""
    freq = sel.mean(0)
    cand = np.where((freq >= 0.10) & (freq <= 0.90))[0]
    rows = []
    for a in range(len(cand)):
        i = cand[a]
        js = cand[a + 1:][np.abs(corr[i, cand[a + 1:]]) >= thr]
        for j in js:
            either = np.mean(sel[:, i] | sel[:, j]); both = np.mean(sel[:, i] & sel[:, j])
            flag = bool(either >= 0.50 and both <= 0.25)
            rows.append(dict(feature_a=names[i], feature_b=names[j], rho=float(corr[i, j]), freq_a=float(freq[i]), freq_b=float(freq[j]),
                             p_either=float(either), p_both=float(both), only_a=float(np.mean(sel[:, i] & ~sel[:, j])),
                             only_b=float(np.mean(~sel[:, i] & sel[:, j])), neither=float(np.mean(~sel[:, i] & ~sel[:, j])),
                             substitute_flag=flag))
    return pd.DataFrame(rows)
