"""Participant bootstrap and permutation inference (guide section 16)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_metric_cis(per: pd.DataFrame, B: int, seed: int) -> dict:
    """per: per-participant errors (columns ae, ae_mean, ae_med) already averaged over repeats.
    Resamples unique participants; keeps each participant's model/baseline errors together."""
    rng = np.random.default_rng(seed)
    n = len(per)
    ae, am, ad = per.ae.to_numpy(), per.ae_mean.to_numpy(), per.ae_med.to_numpy()
    idx = rng.integers(0, n, (B, n))
    mae = ae[idx].mean(1)
    mm, md = am[idx].mean(1), ad[idx].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sk_mean = np.where(mm > 0, 1 - mae / mm, np.nan)
        sk_med = np.where(md > 0, 1 - mae / md, np.nan)
    q = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5])) if np.isfinite(a).any() else (np.nan, np.nan)
    return dict(MAE_ci_low=q(mae)[0], MAE_ci_high=q(mae)[1], skill_mean_ci_low=q(sk_mean)[0], skill_mean_ci_high=q(sk_mean)[1],
                skill_median_ci_low=q(sk_med)[0], skill_median_ci_high=q(sk_med)[1])


def paired_difference_ci(err_a: pd.Series, err_b: pd.Series, B: int, seed: int) -> dict:
    """Bootstrap of participant-level mean absolute-error differences (a - b). Positive favours b."""
    d = (err_a - err_b.reindex(err_a.index)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return dict(mean_diff=float(d.mean()), ci_low=float(np.percentile(m, 2.5)), ci_high=float(np.percentile(m, 97.5)), n=len(d))


def h1_skill(pred: pd.DataFrame, scope: dict, repeats: int, baseline: str = "best_constant") -> dict:
    """Per-procedure skill and T = max over the prespecified procedures.

    baseline='mean' is the original guide statistic; 'best_constant' (AMENDMENT, default) uses the better of the
    train-only mean and median predictors so that H1 is not made easier by an MAE-suboptimal baseline."""
    d = pred[(pred.repeat < repeats) & pred.model_class.isin(scope["classes"]) & pred.feature_matrix.isin(scope["matrices"])]
    skills = {}
    for (m, c), g in d.groupby(["feature_matrix", "model_class"]):
        per = g.assign(ae=(g.y_true - g.y_pred).abs(), am=(g.y_true - g.training_mean_prediction).abs(),
                       ad=(g.y_true - g.training_median_prediction).abs()).groupby("participant_id")[["ae", "am", "ad"]].mean()
        base = per.am.mean() if baseline == "mean" else min(per.am.mean(), per.ad.mean())
        skills[f"{m}/{c}"] = float(1 - per.ae.mean() / base) if base > 0 else np.nan
    vals = [v for v in skills.values() if np.isfinite(v)]
    return dict(skills=skills, T=max(vals) if vals else np.nan, n_procedures=len(skills))


def permutation_pvalue(t_obs: float, t_perm) -> float:
    """p = (1 + #{T_perm >= T_obs}) / (B + 1)."""
    t_perm = np.asarray(t_perm, float)
    return float((1 + np.sum(t_perm >= t_obs)) / (len(t_perm) + 1))
