"""Per-partition stability summaries and cross-partition aggregation (guide sections 13, 14, 15)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .predict import part_dir, per_participant_errors, repeated_cv_metrics
from .stability import (categorize, group_k, h4_coverage, important_flags, pairwise_agreement, spread_summary,
                        substitute_pairs)
from .utils import derive_seed, read_json, write_parquet, write_tsv


def summarize_partition(pdir: Path, cfg: dict, exp: str, matrix: str, cls: str, r: int, f: int):
    """Returns (stability rows, category/spread rows) for one outer partition."""
    ec = cfg["explanations"]
    imp = pd.read_parquet(pdir / "importances.parquet")
    imp = imp[imp.candidate_id != "PRIMARY_ENSEMBLE"]
    subs = pd.read_parquet(pdir / "explanation_subset.parquet")
    sig = read_json(pdir / "signal.json")
    mb = float(imp.mean_baseline_test_mae.iloc[0])
    primary_cap = cfg["rashomon"]["explanation_model_cap"]
    stab, cats = [], []
    for (regime, mtype, eps, cap), sdf in subs[subs.explained].groupby(["regime", "member_type", "epsilon", "cap"]):
        cids = sorted(sdf.candidate_id)
        for level, g in imp[imp.candidate_id.isin(cids)].groupby("explanation_level"):
            piv = g.pivot(index="candidate_id", columns="group_id", values="importance_mean").loc[cids]
            sep = g.pivot(index="candidate_id", columns="group_id", values="permutation_se").loc[cids]
            groups = list(piv.columns)
            M, SE = piv.to_numpy(float), sep.to_numpy(float)
            d = M.shape[1]
            k = group_k(d, atomic=(level == "atomic"))
            seed = derive_seed(cfg["project"]["seed"], "pairs", exp, matrix, cls, r, f, regime, mtype, eps, cap, level)
            row = pairwise_agreement(M, k, ec["max_pairs"], ec["random_jaccard_sims"], seed)
            F = important_flags(M, SE, mb, ec["importance_threshold_fraction_of_baseline_mae"], ec["z_one_sided"])
            freq = F.mean(0)
            spread = spread_summary(M)
            cat = [categorize(x, len(cids)) for x in freq]
            row.update(feature_matrix=matrix, model_class=cls, repeat=r, outer_fold=f, regime=regime, member_type=mtype,
                       epsilon=eps, cap=cap, level=level, n_members_full=int(sdf.n_members.iloc[0]),
                       range_width_median=float(spread.range_width.median()),
                       range_width_norm_median=float(spread.range_width.median() / mb) if mb > 0 else np.nan,
                       n_core=int(sum(c == "core" for c in cat)), n_variable=int(sum(c == "variable" for c in cat)),
                       n_never=int(sum(c == "never_detected" for c in cat)), null_like=sig["null_like"],
                       inner_skill=sig["inner_skill"], mean_baseline_test_mae=mb, experiment_id=exp)
            for fr in ec["threshold_sweep"]:
                Fs = important_flags(M, SE, mb, fr, ec["z_one_sided"]).mean(0)
                row[f"n_core_frac{fr}"] = int((Fs >= 0.90).sum())
            stab.append(row)
            if cap == primary_cap:
                c = spread.copy()
                c.insert(0, "group_id", groups)
                c["important_frequency"] = freq
                c["category"] = cat
                c["range_width_norm"] = c.range_width / mb if mb > 0 else np.nan
                for kcol, v in dict(feature_matrix=matrix, model_class=cls, repeat=r, outer_fold=f, regime=regime,
                                    member_type=mtype, epsilon=eps, level=level, null_like=sig["null_like"], experiment_id=exp).items():
                    c[kcol] = v
                cats.append(c)
    return pd.DataFrame(stab), (pd.concat(cats) if cats else pd.DataFrame())


def aggregate_frequencies(cats: pd.DataFrame) -> pd.DataFrame:
    """Overall selection frequency: equal weight per outer partition (not per model)."""
    keys = ["feature_matrix", "model_class", "regime", "member_type", "epsilon", "level", "group_id"]
    g = cats.groupby(keys).agg(mean_important_frequency=("important_frequency", "mean"), n_partitions=("repeat", "size"),
                               median_range_width=("range_width", "median")).reset_index()
    g["overall_category"] = [categorize(x, 1) for x in g.mean_important_frequency]
    return g


def h4_partition(run_dir, exp: str, matrix: str, r: int, f: int, cfg: dict, regime="full", member_type="global",
                 pct: tuple | None = None) -> pd.DataFrame:
    """Common-importance containment of individual MLP candidates in the Elastic-Net sampled interval."""
    rows = []
    cap = cfg["rashomon"]["explanation_model_cap"]
    eps = cfg["rashomon"]["epsilon_main"]
    data = {}
    for c in ("elastic_net", "mlp"):
        pdir = part_dir(run_dir, exp, matrix, c, r, f)
        if not (pdir / "importances.parquet").exists():
            return pd.DataFrame()
        imp = pd.read_parquet(pdir / "importances.parquet")
        subs = pd.read_parquet(pdir / "explanation_subset.parquet")
        s = subs[(subs.regime == regime) & (subs.member_type == member_type) & (subs.epsilon == eps) & (subs.cap == cap) & subs.explained]
        data[c] = (imp[imp.candidate_id.isin(set(s.candidate_id))], float(imp.mean_baseline_test_mae.iloc[0]))
    for level in sorted(set(data["elastic_net"][0].explanation_level)):
        piv = {c: data[c][0][data[c][0].explanation_level == level].pivot(index="candidate_id", columns="group_id", values="importance_mean")
               for c in data}
        if piv["elastic_net"].empty or piv["mlp"].empty:
            rows.append(dict(feature_matrix=matrix, repeat=r, outer_fold=f, level=level, evaluable=False,
                             n_en=len(piv["elastic_net"]), n_mlp=len(piv["mlp"]), interval=str(pct) if pct else "minmax"))
            continue
        cols = list(piv["elastic_net"].columns)
        res = h4_coverage(piv["elastic_net"].to_numpy(float), piv["mlp"][cols].to_numpy(float), data["elastic_net"][1], pct)
        rows.append(dict(feature_matrix=matrix, repeat=r, outer_fold=f, level=level, evaluable=True, n_en=res["n_en"], n_mlp=res["n_mlp"],
                         median_coverage=float(np.median(res["coverage"])), frac_all_containment=float(np.mean(res["containment"])),
                         median_distance_norm=float(np.nanmedian(res["distance"])), degenerate_en_interval=res["degenerate_interval"],
                         interval=str(pct) if pct else "minmax", regime=regime, member_type=member_type, epsilon=eps, experiment_id=exp))
    return pd.DataFrame(rows)


def substitute_stage(ctx, pdir: Path, matrix: str, cls: str, r: int, f: int, man: dict, cfg: dict) -> pd.DataFrame:
    """Descriptive substitute pairs from NATIVE selection (nonzero coefficient / positive impurity) - training data only."""
    nat_f = pdir / "native.parquet"
    if not nat_f.exists():
        return pd.DataFrame()
    nat = pd.read_parquet(nat_f)
    subs = pd.read_parquet(pdir / "explanation_subset.parquet")
    s = subs[(subs.regime == "full") & (subs.member_type == "local") & (subs.epsilon == cfg["rashomon"]["epsilon_main"])
             & (subs.cap == cfg["rashomon"]["explanation_model_cap"]) & subs.explained]
    nat = nat[nat.candidate_id.isin(set(s.candidate_id))]
    if nat.empty:
        return pd.DataFrame()
    piv = nat.pivot(index="candidate_id", columns="feature_id", values="value")
    names = list(piv.columns)
    sel = np.abs(piv.to_numpy(float)) > 1e-8
    X, nm, _ = ctx.matrix(matrix)
    train = np.asarray(man["repeats"][r][f]["train"])
    idx = [nm.index(c) for c in names]
    from scipy.stats import rankdata

    Rk = np.apply_along_axis(rankdata, 0, X[train][:, idx])
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Rk.T)
    corr = np.nan_to_num(corr)
    df = substitute_pairs(sel, corr, names, cfg["explanations"]["substitute_corr"])
    if df.empty:
        return df
    md = ctx.meta[ctx.meta.matrix == matrix].set_index("feature_id")
    df["same_band"] = [md.loc[a, "band"] == md.loc[b, "band"] for a, b in zip(df.feature_a, df.feature_b)]
    df["same_region"] = [md.loc[a, "region"] == md.loc[b, "region"] for a, b in zip(df.feature_a, df.feature_b)]
    df["feature_matrix"], df["model_class"], df["repeat"], df["outer_fold"] = matrix, cls, r, f
    return df


# ------------------------------------------------------------------ predictive summary table
def metrics_table(pred: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """Aggregate metrics per (matrix, class) with conditional participant-bootstrap percentile intervals."""
    from .statistics import bootstrap_metric_cis

    rows = []
    for (m, c), d in pred.groupby(["feature_matrix", "model_class"]):
        met = repeated_cv_metrics(d)
        ci = bootstrap_metric_cis(per_participant_errors(d), B, derive_seed(seed, "boot", m, c))
        rows.append(dict(feature_matrix=m, model_class=c, **met, **ci, ci_method="participant bootstrap, conditional on fitted CV models"))
    return pd.DataFrame(rows)
