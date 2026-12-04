"""Job orchestration: every (matrix, class, repeat, fold) partition is an independent, resumable job."""
from __future__ import annotations

import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (aggregate_frequencies, h4_partition, metrics_table, native_en_summary, primary_ensemble_summary,
                       range_violation_table, substitute_stage, summarize_partition)
from .audit import sample_branch
from .config import config_hash
from .context import Ctx
from .explain import explain_partition
from .predict import part_dir, predict_partition, per_participant_errors
from .rashomon import global_membership, screen_partition
from .splits import make_nested_splits, split_ids_view
from .statistics import h1_skill, paired_difference_ci, permutation_pvalue
from .utils import (assert_unique_keys, derive_seed, hash_array, read_json, write_json, write_parquet, write_tsv)


# ------------------------------------------------------------------ splits and job lists
def get_manifest(cfg, ctx: Ctx, y=None, tag="", n_repeats=None):
    cv = sample_branch(ctx.n, cfg)
    return make_nested_splits(ctx.ids, ctx.y if y is None else y, cv, ctx.master, tag, n_repeats)


def save_manifest(cfg, ctx, run_dir: Path, man):
    write_json(run_dir / "split_manifest.json", split_ids_view(man))


def eeg_jobs(cfg, man, matrices=None, classes=None, repeats=None, folds=None):
    matrices = matrices or cfg["models"]["matrices"]
    classes = classes or cfg["models"]["classes"]
    R = range(len(man["repeats"])) if repeats is None else repeats
    for m, c in itertools.product(matrices, classes):
        for r in R:
            for f in (range(len(man["repeats"][r])) if folds is None else folds):
                yield m, c, r, f


def extra_predict_jobs(ctx, man, repeats=None, folds=None):
    """Covariate baselines and the matched incremental-value comparison (only if covariates exist)."""
    if ctx.cov is None:
        return
    R = range(len(man["repeats"])) if repeats is None else repeats
    for (m, c) in [("covariates", "covariate_ridge"), ("covariates", "elastic_net"), ("channel_cov", "elastic_net")]:
        for r in R:
            for f in (range(len(man["repeats"][r])) if folds is None else folds):
                yield m, c, r, f


# ------------------------------------------------------------------ stage runners
def run_predict(cfg, ctx, man, run_dir, run_id, exp="core", variant="standard", y=None, **flt):
    y = ctx.y if y is None else y
    sel = {k: v for k, v in flt.items() if k in ("matrices", "classes", "repeats", "folds")}
    jobs = [] if flt.get("only_extra") else list(eeg_jobs(cfg, man, **sel))
    if not flt.get("no_extra") and (flt.get("matrices") is None or flt.get("only_extra")):
        jobs += list(extra_predict_jobs(ctx, man, flt.get("repeats"), flt.get("folds")))   # covariate baselines + incremental pair
    for m, c, r, f in jobs:
        predict_partition(ctx, m, c, r, f, y, man, part_dir(run_dir, exp, m, c, r, f), run_id, exp, variant)
    return len(jobs)


def run_rashomon(cfg, ctx, man, run_dir, exp="core", y=None, mode="main", main_exp="core", **flt):
    y = ctx.y if y is None else y
    n = 0
    for m, c, r, f in eeg_jobs(cfg, man, **flt):
        main_dir = part_dir(run_dir, main_exp, m, c, r, f) if mode == "sens" else None
        screen_partition(ctx, m, c, r, f, y, man, part_dir(run_dir, exp, m, c, r, f), exp, mode, main_dir)
        n += 1
    return n


def run_explain(cfg, ctx, man, run_dir, run_id, exp="core", variant="standard", y=None, classes_for_global=None,
                use_global=True, save_models=True, **flt):
    y = ctx.y if y is None else y
    n = 0
    eps = cfg["rashomon"]["epsilon_sweep"]
    for m, c, r, f in eeg_jobs(cfg, man, **flt):
        gdf = None
        if use_global:
            gdf = global_membership(run_dir, exp, m, r, f, classes_for_global or cfg["models"]["classes"], eps)
        explain_partition(ctx, m, c, r, f, y, man, part_dir(run_dir, exp, m, c, r, f), exp, run_id, gdf, variant, save_models)
        n += 1
    return n


# ------------------------------------------------------------------ aggregation
def aggregate(cfg, ctx, man, run_dir: Path, run_id: str, exp="core", variant="standard"):
    """Merge partition outputs into the schema files of guide section 18 and compute summaries."""
    run_dir = Path(run_dir)
    base = run_dir / "partitions" / exp
    preds, stab, cats, h4, subs_df, rash, imps, nat_en, rules = [], [], [], [], [], [], [], [], []
    for pdir in sorted(base.glob("*__*/r*_f*")):
        matrix, cls = pdir.parent.name.split("__")
        if cls == "GLOBAL":
            continue
        r, f = int(pdir.name[1:3]), int(pdir.name.split("_f")[1])
        if (pdir / "predictions.parquet").exists():
            preds.append(pd.read_parquet(pdir / "predictions.parquet"))
        if (pdir / "importances.parquet").exists():
            s, c = summarize_partition(pdir, cfg, exp, matrix, cls, r, f)
            stab.append(s)
            cats.append(c)
            imps.append(pd.read_parquet(pdir / "importances.parquet"))
            if cls == "elastic_net":
                ne = native_en_summary(pdir, matrix, r, f)
                if len(ne):
                    nat_en.append(ne)
            if (pdir / "tree_rules.jsonl").exists():
                for line in (pdir / "tree_rules.jsonl").read_text().splitlines():
                    rules.append(dict(feature_matrix=matrix, repeat=r, outer_fold=f, **json.loads(line)))
            if cls == "elastic_net" and matrix in ("channel", "region", "band") and ctx is not None:
                sp = substitute_stage(ctx, pdir, matrix, cls, r, f, man, cfg)
                if not sp.empty:
                    subs_df.append(sp)
        if (pdir / "membership.parquet").exists():
            mem = pd.read_parquet(pdir / "membership.parquet")
            sc = pd.read_parquet(pdir / "candidate_scores.parquet")
            sig = read_json(pdir / "signal.json")
            for (regime, eps), d in mem.groupby(["regime", "epsilon"]):
                s_all = sc[sc.regime == regime]
                rash.append(dict(feature_matrix=matrix, model_class=cls, repeat=r, outer_fold=f, regime=regime, epsilon=eps,
                                 attempted=len(s_all), successful=int(s_all.success.sum()), failed=int((~s_all.success).sum()),
                                 retained=int(d.member_local.sum()),
                                 accept_frac_attempted=d.member_local.sum() / max(len(s_all), 1),
                                 accept_frac_successful=d.member_local.sum() / max(int(s_all.success.sum()), 1),
                                 distinct_oof_vectors_1e6=int(s_all[s_all.candidate_id.isin(set(d[d.member_local].candidate_id))].oof_hash_1e6.nunique()),
                                 inner_skill=sig["inner_skill"], null_like=sig["null_like"]))
        gp = part_dir(run_dir, exp, matrix, "GLOBAL", r, f) / "membership_global.parquet" if False else None
    out = {}
    if preds:
        P = pd.concat(preds, ignore_index=True)
        assert_unique_keys(P, ["feature_matrix", "model_class", "repeat", "outer_fold", "participant_id"], "predictions")
        write_parquet(P, run_dir / f"predictions_{exp}.parquet")
        mt = metrics_table(P, cfg["statistics"]["bootstrap_replicates"], ctx.master if ctx else 0)
        mt.insert(0, "experiment_id", exp)
        write_tsv(mt, run_dir / f"metrics_summary_{exp}.tsv")
        out["metrics"] = mt
        write_tsv(range_violation_table(P, cfg["data"].get("target_range")), run_dir / f"range_violations_{exp}.tsv")
    if stab:
        S = pd.concat(stab, ignore_index=True)
        write_parquet(S, run_dir / f"stability_{exp}.parquet")
        out["stability"] = S
    if cats:
        C = pd.concat([c for c in cats if len(c)], ignore_index=True)
        write_tsv(C, run_dir / f"feature_categories_{exp}.tsv")
        write_tsv(aggregate_frequencies(C), run_dir / f"feature_frequency_overall_{exp}.tsv")
    if imps:
        I = pd.concat(imps, ignore_index=True)
        write_parquet(I, run_dir / f"importances_{exp}.parquet")
        per, summ = primary_ensemble_summary(I, cfg)
        if len(summ):
            write_tsv(per, run_dir / f"primary_ensemble_importance_{exp}.tsv")
            write_tsv(summ, run_dir / f"primary_ensemble_importance_summary_{exp}.tsv")
    if nat_en:
        write_tsv(pd.concat(nat_en, ignore_index=True), run_dir / f"native_elastic_net_summary_{exp}.tsv")
    if rules:
        (run_dir / f"tree_rules_{exp}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rules))
    if rash:
        write_parquet(pd.DataFrame(rash), run_dir / f"rashomon_summary_{exp}.parquet")
    if subs_df:
        write_parquet(pd.concat(subs_df, ignore_index=True), run_dir / f"substitute_pairs_{exp}.parquet")
    # H4 (needs EN + MLP in the same partitions)
    if {"elastic_net", "mlp"} <= set(cfg["models"]["classes"]):
        for m, r, f in {(p.parent.name.split("__")[0], int(p.name[1:3]), int(p.name.split("_f")[1])) for p in base.glob("*__mlp/r*_f*")}:
            for pct in (None, (5, 95)):
                d = h4_partition(run_dir, exp, m, r, f, cfg, pct=pct)
                if len(d):
                    h4.append(d)
    if h4:
        write_parquet(pd.concat(h4, ignore_index=True), run_dir / f"h4_coverage_{exp}.parquet")
    return out


def incremental_table(run_dir: Path, cfg, exp="core") -> pd.DataFrame | None:
    """Matched covariate-only EN vs covariates + channel EEG EN (same grid and splits) + paired bootstrap."""
    f = Path(run_dir) / f"predictions_{exp}.parquet"
    if not f.exists():
        return None
    P = pd.read_parquet(f)
    a = P[(P.feature_matrix == "covariates") & (P.model_class == "elastic_net")]
    b = P[(P.feature_matrix == "channel_cov") & (P.model_class == "elastic_net")]
    if a.empty or b.empty:
        return None
    ea, eb = per_participant_errors(a).ae, per_participant_errors(b).ae
    res = paired_difference_ci(ea, eb, cfg["statistics"]["bootstrap_replicates"], derive_seed(cfg["project"]["seed"], "incr"))
    res.update(comparison="MAE(cov-only EN) - MAE(cov+channel EN); positive favours adding EEG", experiment_id=exp)
    df = pd.DataFrame([res])
    write_tsv(df, Path(run_dir) / f"incremental_value_{exp}.tsv")
    return df


# ------------------------------------------------------------------ permutation inference
def shuffled_target(ctx: Ctx, tag: str, pid: int) -> np.ndarray:
    rng = np.random.default_rng(derive_seed(ctx.master, tag, pid))
    return ctx.y[rng.permutation(ctx.n)]


def run_h1_permutation(cfg, ctx, run_dir, run_id, pid: int, variant="standard") -> dict:
    out = Path(run_dir) / "permutations" / "h1" / f"p{pid:04d}.json"
    if out.exists():
        return read_json(out)
    sc = cfg["statistics"]["h1_scope"]
    R = cfg["statistics"]["h1_repeats"]
    yp = shuffled_target(ctx, "h1y", pid)
    man = get_manifest(cfg, ctx, y=yp, n_repeats=R)          # strata rebuilt from the SHUFFLED target
    exp = f"h1perm/p{pid:04d}"
    t0 = time.time()
    for m, c, r, f in eeg_jobs(cfg, man, sc["matrices"], sc["classes"], range(R)):
        predict_partition(ctx, m, c, r, f, yp, man, part_dir(run_dir, exp, m, c, r, f), run_id, exp, variant)
    pred = pd.concat([pd.read_parquet(p) for p in (Path(run_dir) / "partitions" / exp).glob("*__*/r*_f*/predictions.parquet")])
    st = h1_skill(pred, sc, R)
    res = dict(permutation_id=pid, target_hash=hash_array(yp), T=st["T"], skills=st["skills"], status="complete", seconds=time.time() - t0)
    write_json(out, res)
    shutil.rmtree(Path(run_dir) / "partitions" / "h1perm" / f"p{pid:04d}", ignore_errors=True)  # keep only the statistic
    return res


def collect_h1(cfg, run_dir, exp="core") -> dict:
    run_dir = Path(run_dir)
    P = pd.read_parquet(run_dir / f"predictions_{exp}.parquet")
    sc, R = cfg["statistics"]["h1_scope"], cfg["statistics"]["h1_repeats"]
    obs = h1_skill(P, sc, R)
    files = sorted((run_dir / "permutations" / "h1").glob("p*.json"))
    perms = [read_json(f) for f in files]
    done = [p["T"] for p in perms if p.get("status") == "complete" and np.isfinite(p["T"])]
    intended = cfg["statistics"]["h1_label_permutations"]
    res = dict(T_observed=obs["T"], observed_skills=obs["skills"], n_permutations_completed=len(done),
               n_permutations_intended=intended, p_value=permutation_pvalue(obs["T"], done) if done else None,
               interim=len(done) < intended, scope=sc, repeats=R, baseline="best_constant (amendment)",
               note="p = (1 + #{T_perm >= T_obs}) / (B + 1); unconditional on covariates")
    write_json(run_dir / "h1_result.json", res)
    write_parquet(pd.DataFrame([dict(permutation_id=p["permutation_id"], target_hash=p["target_hash"], statistic=p["T"], status=p["status"]) for p in perms]),
                  run_dir / "permutation_statistics.parquet") if perms else None
    return res


def run_explanation_null(cfg, ctx, run_dir, run_id, pid: int, variant="standard") -> dict:
    """Full re-run (screening, sets, grouped explanations) under a shuffled target, same scope/caps/thresholds."""
    out = Path(run_dir) / "permutations" / "explanation" / f"p{pid:04d}.parquet"
    if out.exists():
        return {"status": "complete"}
    sc = cfg["statistics"]["explanation_null_scope"]
    R = sc["repeats"]
    yp = shuffled_target(ctx, "expy", pid)
    man = get_manifest(cfg, ctx, y=yp, n_repeats=R)
    exp = f"expnull/p{pid:04d}"
    rows = []
    for m, c, r, f in eeg_jobs(cfg, man, sc["matrices"], sc["classes"], range(R)):
        pdir = part_dir(run_dir, exp, m, c, r, f)
        predict_partition(ctx, m, c, r, f, yp, man, pdir, run_id, exp, variant)
        screen_partition(ctx, m, c, r, f, yp, man, pdir, exp)
    for m, c, r, f in eeg_jobs(cfg, man, sc["matrices"], sc["classes"], range(R)):
        gdf = global_membership(run_dir, exp, m, r, f, sc["classes"], cfg["rashomon"]["epsilon_sweep"])
        pdir = part_dir(run_dir, exp, m, c, r, f)
        explain_partition(ctx, m, c, r, f, yp, man, pdir, exp, run_id, gdf, variant, save_models=False)
        s, _ = summarize_partition(pdir, cfg, exp, m, c, r, f)
        pred = pd.read_parquet(pdir / "predictions.parquet")
        met = {k: v for k, v in __import__("pd_eeg.predict", fromlist=["x"]).repeated_cv_metrics(pred).items() if k.startswith("skill")}
        s = s.assign(permutation_id=pid, **met)
        rows.append(s)
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    write_parquet(df, out)
    shutil.rmtree(Path(run_dir) / "partitions" / "expnull" / f"p{pid:04d}", ignore_errors=True)
    return {"status": "complete", "rows": len(df)}


def collect_explanation_null(cfg, run_dir, exp="core") -> pd.DataFrame | None:
    run_dir = Path(run_dir)
    files = sorted((run_dir / "permutations" / "explanation").glob("p*.parquet"))
    if not files or not (run_dir / f"stability_{exp}.parquet").exists():
        return None
    null = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    real = pd.read_parquet(run_dir / f"stability_{exp}.parquet")
    sc = cfg["statistics"]["explanation_null_scope"]
    keep = lambda d: d[(d.regime == "full") & (d.member_type == "local") & (d.epsilon == cfg["rashomon"]["epsilon_main"])
                       & (d.cap == cfg["rashomon"]["explanation_model_cap"]) & d.model_class.isin(sc["classes"])
                       & d.feature_matrix.isin(sc["matrices"]) & (d.repeat < sc["repeats"])]
    metrics = ["J_adj", "J_obs", "spearman_mean", "range_width_norm_median", "n_core", "valid_pair_frac", "frac_models_with_positive", "n_members"]
    rn, rr = keep(null), keep(real)
    rows = []
    for (lvl, mat, cls), d in rr.groupby(["level", "feature_matrix", "model_class"]):
        dn = rn[(rn.level == lvl) & (rn.feature_matrix == mat) & (rn.model_class == cls)]
        for mname in metrics:
            if mname not in d:
                continue
            per_perm = dn.groupby("permutation_id")[mname].mean() if len(dn) else pd.Series(dtype=float)
            rows.append(dict(level=lvl, feature_matrix=mat, model_class=cls, metric=mname, real_median=float(d[mname].median()),
                             null_median=float(per_perm.median()) if len(per_perm) else np.nan,
                             null_q05=float(per_perm.quantile(.05)) if len(per_perm) else np.nan,
                             null_q95=float(per_perm.quantile(.95)) if len(per_perm) else np.nan,
                             n_null_permutations=int(len(per_perm)), n_intended=cfg["statistics"]["explanation_label_permutations"],
                             undefined_null_rate=float(dn[mname].isna().mean()) if len(dn) else np.nan))
    res = pd.DataFrame(rows)
    write_tsv(res, run_dir / "explanation_null_comparison.tsv")
    return res


def completion_report(cfg, ctx, man, run_dir, exp="core") -> dict:
    """Which expected partition outputs exist? Lets cluster-array runs mark stages complete/pending honestly."""
    rep = {}
    for stage, fname, cells in [
            ("predict", "predictions.parquet", list(eeg_jobs(cfg, man)) + list(extra_predict_jobs(ctx, man))),
            ("rashomon", "membership.parquet", list(eeg_jobs(cfg, man))),
            ("explain", "importances.parquet", list(eeg_jobs(cfg, man)))]:
        miss = [c for c in cells if not (part_dir(run_dir, exp, *c) / fname).exists()]
        rep[stage] = dict(expected=len(cells), missing=len(miss), first_missing=[list(c) for c in miss[:5]])
    return rep
