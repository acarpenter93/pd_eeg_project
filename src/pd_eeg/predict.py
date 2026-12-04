"""Nested-CV prediction with baselines (guide sections 10 and 15)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .context import Ctx
from .models import Preproc, complexity_key, fit_specs, primary_specs, _ystd
from .utils import atomic_write_bytes, write_json, write_parquet


def part_dir(run_dir, exp: str, matrix: str, cls: str, r: int, f: int) -> Path:
    return Path(run_dir) / "partitions" / exp / f"{matrix}__{cls}" / f"r{r:02d}_f{f}"


def val_concat(inner) -> np.ndarray:
    return np.concatenate([np.asarray(i["val"]) for i in inner])


def boost_for(ctx: Ctx, matrix: str) -> float:
    return ctx.cfg["models"]["covariate_penalty_relaxation"] if matrix.endswith("_cov") else 1.0


def score_specs(ctx: Ctx, specs, matrix, y, train, inner, cache_file: Path | None, tag: str):
    """Pooled inner out-of-fold predictions for every spec (same inner splits for all). Cached and resumable.
    Returns (oof dict id->array, err dict id->message)."""
    X, _, cmask = ctx.matrix(matrix)
    boost = boost_for(ctx, matrix)
    cache = {}
    if cache_file is not None and Path(cache_file).exists():
        with open(cache_file, "rb") as fh:
            cache = pickle.load(fh)
    todo = [s for s in specs if s["id"] not in cache]
    if todo:
        oof = {s["id"]: [] for s in todo}
        err = {}
        for k, sp in enumerate(inner):
            tr, va = np.asarray(sp["train"]), np.asarray(sp["val"])
            models = fit_specs(todo, X[tr], y[tr], ctx.cfg, f"{tag}|inner{k}", cmask, boost)
            for s in todo:
                m = models[s["id"]]
                if isinstance(m, Exception):
                    err[s["id"]] = repr(m)
                else:
                    oof[s["id"]].append(m.predict(X[va]))
        for s in todo:
            cache[s["id"]] = f"ERR:{err[s['id']]}" if s["id"] in err else np.concatenate(oof[s["id"]])
        if cache_file is not None:
            atomic_write_bytes(cache_file, pickle.dumps(cache))
    res = {s["id"]: cache[s["id"]] for s in specs}
    oof = {k: v for k, v in res.items() if not isinstance(v, str)}
    err = {k: v for k, v in res.items() if isinstance(v, str)}
    return oof, err


def pooled_mae(oof: dict, y_val: np.ndarray) -> dict:
    return {k: float(np.mean(np.abs(y_val - v))) if np.isfinite(v).all() else np.nan for k, v in oof.items()}


def select_best(specs, L: dict, tol: float = 1e-8):
    """Lowest pooled MAE; numerical ties (<=1e-8) broken by simpler complexity, then candidate id."""
    ok = [s for s in specs if np.isfinite(L.get(s["id"], np.nan))]
    if not ok:
        return None
    best = min(L[s["id"]] for s in ok)
    tied = [s for s in ok if L[s["id"]] <= best + tol]
    return sorted(tied, key=lambda s: (complexity_key(s), s["id"]))[0]


def inner_mean_baseline_mae(y, inner) -> float:
    """Pooled inner-CV MAE of the training-mean constant (denominator of the weak-signal gate)."""
    errs = []
    for sp in inner:
        tr, va = np.asarray(sp["train"]), np.asarray(sp["val"])
        errs.append(np.abs(y[va] - y[tr].mean()))
    return float(np.concatenate(errs).mean())


def fit_ridge(X, y, alpha, cmask):
    pre = Preproc(cmask, 1.0).fit(X)
    Z = pre.transform(X)
    mu, sd = _ystd(y)
    est = Ridge(alpha=alpha).fit(Z, (y - mu) / sd) if Z.shape[1] else None
    return lambda Xn: (est.predict(pre.transform(Xn)) if est is not None else np.zeros(len(Xn))) * sd + mu


def predict_partition(ctx: Ctx, matrix: str, cls: str, r: int, f: int, y: np.ndarray, man: dict, outdir: Path,
                      run_id: str, exp: str, variant: str = "standard") -> pd.DataFrame:
    """Tune (inner CV, primary budget), refit on the outer training set, predict the outer test fold ONCE."""
    outdir = Path(outdir)
    out_file = outdir / "predictions.parquet"
    if out_file.exists():
        return pd.read_parquet(out_file)
    part = man["repeats"][r][f]
    train, test, inner = np.asarray(part["train"]), np.asarray(part["test"]), part["inner"]
    yv = y[val_concat(inner)]
    tag = f"{exp}|{matrix}|{cls}|r{r}|f{f}"
    X, _, cmask = ctx.matrix(matrix)
    if cls == "covariate_ridge":
        alphas = np.logspace(-4, 4, 25)
        losses = {}
        for a in alphas:
            oofs = []
            for sp in inner:
                tr, va = np.asarray(sp["train"]), np.asarray(sp["val"])
                oofs.append(fit_ridge(X[tr], y[tr], a, cmask)(X[va]))
            losses[a] = float(np.mean(np.abs(yv - np.concatenate(oofs))))
        best_a = min(sorted(losses, reverse=True), key=lambda a: (losses[a], -a))
        pred = fit_ridge(X[train], y[train], best_a, cmask)(X[test])
        sel = f"ridge_alpha={best_a:.6g}"
        info = dict(selected=sel)
    else:
        specs = primary_specs(cls, ctx.cfg, ctx.master)
        oof, err = score_specs(ctx, specs, matrix, y, train, inner, outdir / "primary_cache.pkl", tag)
        L = pooled_mae(oof, yv)
        best = select_best(specs, L)
        if best is None:
            write_json(outdir / "FAILED.json", dict(errors=err))
            raise RuntimeError(f"all candidates failed for {tag}")
        models = fit_specs([best], X[train], y[train], ctx.cfg, f"{tag}|outer", cmask, boost_for(ctx, matrix))
        m = models[best["id"]]
        if isinstance(m, Exception):
            raise m
        pred = m.predict(X[test])
        sel = best["id"]
        info = dict(selected=sel, params=best["params"], inner_mae=L[best["id"]], n_failed=len(err),
                    epochs=getattr(m, "info", {}).get("epochs"))
    df = pd.DataFrame(dict(
        run_id=run_id, experiment_id=exp, preprocessing_variant=variant, feature_matrix=matrix, model_class=cls,
        repeat=r, outer_fold=f, participant_id=ctx.ids[test], y_true=y[test], y_pred=pred,
        training_mean_prediction=float(y[train].mean()), training_median_prediction=float(np.median(y[train])),
        selected_setting_id=sel, train_ids_hash=part["train_hash"], test_ids_hash=part["test_hash"]))
    tr_ = ctx.cfg["data"].get("target_range")
    # predictions are NOT clipped (primary analysis); instrument-range violations are only flagged
    df["out_of_instrument_range"] = False if not tr_ else ((df.y_pred < tr_[0]) | (df.y_pred > tr_[1])).to_numpy()
    write_parquet(df, out_file)
    write_json(outdir / "selected.json", info)
    return df


# ------------------------------------------------------------------ aggregate metrics (guide section 15)
def repeated_cv_metrics(pred: pd.DataFrame) -> dict:
    """MAE = mean_i(mean_r |y - pred|) ; RMSE = sqrt(mean_i(mean_r (y - pred)^2)); mean/median baselines likewise.
    Error is averaged over repeats BEFORE anything is averaged over participants (not averaging predictions)."""
    g = pred.assign(ae=(pred.y_true - pred.y_pred).abs(), se=(pred.y_true - pred.y_pred) ** 2,
                    ae_mean=(pred.y_true - pred.training_mean_prediction).abs(),
                    ae_med=(pred.y_true - pred.training_median_prediction).abs(),
                    se_mean=(pred.y_true - pred.training_mean_prediction) ** 2)
    per = g.groupby("participant_id")[["ae", "se", "ae_mean", "ae_med", "se_mean"]].mean()
    mae, mae_mean, mae_med = per.ae.mean(), per.ae_mean.mean(), per.ae_med.mean()
    out = dict(MAE=mae, RMSE=float(np.sqrt(per.se.mean())), MAE_mean_baseline=mae_mean, MAE_median_baseline=mae_med,
               skill_vs_mean=(1 - mae / mae_mean) if mae_mean > 0 else np.nan,
               skill_vs_median=(1 - mae / mae_med) if mae_med > 0 else np.nan, n_participants=len(per))
    sp, r2 = [], []
    from scipy.stats import spearmanr

    for _, d in pred.groupby("repeat"):
        if d.y_true.nunique() > 1 and d.y_pred.nunique() > 1:
            sp.append(spearmanr(d.y_true, d.y_pred)[0])
        ss = ((d.y_true - d.y_true.mean()) ** 2).sum()
        r2.append(1 - ((d.y_true - d.y_pred) ** 2).sum() / ss if ss > 0 else np.nan)
    out.update(spearman_mean=float(np.nanmean(sp)) if sp else np.nan, r2_mean=float(np.nanmean(r2)) if r2 else np.nan,
               n_repeats=int(pred.repeat.nunique()))
    return out


def per_participant_errors(pred: pd.DataFrame) -> pd.DataFrame:
    g = pred.assign(ae=(pred.y_true - pred.y_pred).abs(), ae_mean=(pred.y_true - pred.training_mean_prediction).abs(),
                    ae_med=(pred.y_true - pred.training_median_prediction).abs())
    return g.groupby("participant_id")[["ae", "ae_mean", "ae_med"]].mean()
