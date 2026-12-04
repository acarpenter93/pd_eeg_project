"""Robustness analyses: bootstrap refits, ICA sensitivity, conditional explanation bootstrap (sections 7.3, 11.5, 16.2)."""
from __future__ import annotations

from pathlib import Path

import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice")
import pandas as pd

from . import jobs
from .config import config_hash, derived_dir, metadata_dir
from .context import load_context
from .data_stages import features_stage, preprocess_stage
from .predict import part_dir, per_participant_errors
from .stability import group_k, important_flags, pairwise_agreement
from .statistics import paired_difference_ci
from .utils import derive_seed, read_json, write_tsv


def bootstrap_refits_stage(cfg, ctx, man, run_dir, run_id, variant="standard", **flt):
    """Separately labelled training-perturbation sensitivity: best structural setting x B bootstrap recipes (channel matrix)."""
    flt = dict(flt)
    flt.setdefault("matrices", ["channel"])
    jobs.run_rashomon(cfg, ctx, man, run_dir, exp="bootstrap_refits", mode="sens", main_exp="core", **flt)
    jobs.run_explain(cfg, ctx, man, run_dir, run_id, exp="bootstrap_refits", variant=variant, use_global=False, **flt)
    return jobs.aggregate(cfg, ctx, man, run_dir, run_id, exp="bootstrap_refits", variant=variant)


def ica_sensitivity_stage(cfg, run_dir, run_id):
    """Repeat channel-feature prediction, sets and explanation summaries after deterministic ICA artifact handling.
    Both pipelines are re-run on the SHARED cohort with ONE shared split plan, so cleaning is the only difference."""
    preprocess_stage(cfg, "ica")
    features_stage(cfg, "ica")
    a = pd.read_csv(derived_dir(cfg, "standard") / "participants.tsv", sep="\t")
    b = pd.read_csv(derived_dir(cfg, "ica") / "participants.tsv", sep="\t")
    shared = sorted(set(a.participant_id) & set(b.participant_id))
    report = dict(n_standard=len(a), n_ica=len(b), n_shared=len(shared))
    if len(shared) < 15:
        report["status"] = "infeasible: fewer than 15 shared participants"
        return report
    rows = []
    stab_all = {}
    man = None
    for variant in ("standard", "ica"):
        ctx = load_context(cfg, variant, restrict_ids=shared)
        if man is None:
            man = jobs.get_manifest(cfg, ctx, tag="ica_shared")
        exp = f"ica_sensitivity_{variant}"
        flt = dict(matrices=["channel"], classes=["elastic_net"])
        jobs.run_predict(cfg, ctx, man, run_dir, run_id, exp=exp, variant=variant, no_extra=True, **flt)
        jobs.run_rashomon(cfg, ctx, man, run_dir, exp=exp, **flt)
        jobs.run_explain(cfg, ctx, man, run_dir, run_id, exp=exp, variant=variant, classes_for_global=["elastic_net"], **flt)
        out = jobs.aggregate(cfg, ctx, man, run_dir, run_id, exp=exp, variant=variant)
        stab_all[variant] = out.get("stability")
        m = out["metrics"].iloc[0].to_dict()
        m["variant"] = variant
        rows.append(m)
        pr = pd.read_parquet(Path(run_dir) / f"predictions_{exp}.parquet")
        stab_all[variant + "_err"] = per_participant_errors(pr).ae
    d = paired_difference_ci(stab_all["standard_err"], stab_all["ica_err"], cfg["statistics"]["bootstrap_replicates"],
                             derive_seed(cfg["project"]["seed"], "icadiff"))
    d["comparison"] = "MAE(standard) - MAE(ICA); positive favours ICA"
    comp = pd.DataFrame(rows)
    write_tsv(comp, Path(run_dir) / "ica_comparison_metrics.tsv")
    write_tsv(pd.DataFrame([d]), Path(run_dir) / "ica_paired_difference.tsv")
    st = []
    for v in ("standard", "ica"):
        s = stab_all[v]
        s = s[(s.regime == "full") & (s.member_type == "local") & (s.epsilon == cfg["rashomon"]["epsilon_main"])
              & (s.cap == cfg["rashomon"]["explanation_model_cap"])]
        st.append(s.groupby("level")[["J_adj", "J_obs", "spearman_mean", "range_width_norm_median", "n_core"]].median().assign(variant=v))
    write_tsv(pd.concat(st).reset_index(), Path(run_dir) / "ica_comparison_stability.tsv")
    report.update(status="complete", paired_difference=d)
    return report


def explanation_bootstrap(cfg, ctx, run_dir, exp="core", B=None, matrix="channel", cls="elastic_net", seed_tag="expboot"):
    """Conditional evaluation-participant bootstrap of grouped-explanation summaries (guide 16.2).

    One global resample of participant IDs per draw (multiplicity weights), applied to every outer partition's saved
    per-participant mean loss increases; the frozen explained candidates, permutation donors and group definitions stay
    fixed, and the Monte-Carlo SE is held fixed. NOT full model-search uncertainty."""
    B = B or cfg["statistics"]["bootstrap_replicates"]
    run_dir = Path(run_dir)
    ec = cfg["explanations"]
    cap, eps = cfg["rashomon"]["explanation_model_cap"], cfg["rashomon"]["epsilon_main"]
    parts = []
    for pdir in sorted((run_dir / "partitions" / exp / f"{matrix}__{cls}").glob("r*_f*")):
        if not (pdir / "participant_loss.npz").exists():
            continue
        z = np.load(pdir / "participant_loss.npz", allow_pickle=False)
        subs = pd.read_parquet(pdir / "explanation_subset.parquet")
        s = subs[(subs.regime == "full") & (subs.member_type == "local") & (subs.epsilon == eps) & (subs.cap == cap) & subs.explained]
        models = list(map(str, z["models"]))
        keep = [i for i, m in enumerate(models) if m in set(s.candidate_id)]
        imp = pd.read_parquet(pdir / "importances.parquet")
        se = {lv: imp[imp.explanation_level == lv].pivot(index="candidate_id", columns="group_id", values="permutation_se") for lv in set(imp.explanation_level)}
        parts.append(dict(z=z, keep=keep, models=models, se=se, test=z["test_pos"], base_ae=z["base_ae"], y=z["y_test"],
                          ytr_mean=float(np.mean(ctx.y[[i for i in range(ctx.n) if i not in set(z["test_pos"])]]))))
    if not parts:
        return None
    levels = [lv for lv in ("channel", "region", "band") if f"{lv}__delta_pp" in parts[0]["z"].files]
    rng = np.random.default_rng(derive_seed(ctx.master, seed_tag, matrix, cls))
    rows = []
    for b in range(B + 1):
        w = np.ones(ctx.n) if b == 0 else np.bincount(rng.integers(0, ctx.n, ctx.n), minlength=ctx.n).astype(float)
        agg = {lv: [] for lv in levels}
        for P in parts:
            wt = w[P["test"]]
            if wt.sum() == 0:
                continue
            mb = float((wt * np.abs(P["y"] - P["ytr_mean"])).sum() / wt.sum())
            for lv in levels:
                D = P["z"][f"{lv}__delta_pp"][P["keep"]]              # [M,G,n]
                M = (D * wt[None, None, :]).sum(2) / wt.sum()
                groups = list(map(str, P["z"][f"{lv}__groups"]))
                SE = P["se"][lv].loc[[P["models"][i] for i in P["keep"]], groups].to_numpy(float)
                res = pairwise_agreement(M, group_k(M.shape[1]), ec["max_pairs"], min(ec["random_jaccard_sims"], 2000), 0)
                F = important_flags(M, SE, mb, ec["importance_threshold_fraction_of_baseline_mae"], ec["z_one_sided"])
                agg[lv].append((res["J_adj"], res["spearman_mean"], int((F.mean(0) >= 0.9).sum())))
        row = dict(draw=b)
        for lv in levels:
            a = np.array(agg[lv], float)
            row[f"J_adj_{lv}"] = np.nanmedian(a[:, 0]) if len(a) else np.nan
            row[f"spearman_{lv}"] = np.nanmedian(a[:, 1]) if len(a) else np.nan
            row[f"n_core_{lv}"] = np.nanmedian(a[:, 2]) if len(a) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    est, bs = df.iloc[0], df.iloc[1:]
    out = []
    for c in [c for c in df.columns if c != "draw"] + ["H3_Jadj_region_minus_channel", "H3_Jadj_band_minus_channel"]:
        if c.startswith("H3_"):
            lv = c.split("_")[2]
            if f"J_adj_{lv}" not in df or "J_adj_channel" not in df:
                continue
            e = est[f"J_adj_{lv}"] - est["J_adj_channel"]
            v = (bs[f"J_adj_{lv}"] - bs["J_adj_channel"]).to_numpy(float)
        else:
            e, v = est[c], bs[c].to_numpy(float)
        out.append(dict(metric=c, estimate=e, ci_low=np.nanpercentile(v, 2.5) if np.isfinite(v).any() else np.nan,
                        ci_high=np.nanpercentile(v, 97.5) if np.isfinite(v).any() else np.nan, n_draws=B,
                        interval_type="conditional evaluation-participant bootstrap (frozen sets/donors/groups)"))
    res = pd.DataFrame(out)
    write_tsv(res, run_dir / f"explanation_bootstrap_{exp}.tsv")
    return res
