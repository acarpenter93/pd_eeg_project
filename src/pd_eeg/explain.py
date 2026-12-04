"""Explanation subsets, native importances and common grouped-permutation importance (guide section 12)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .context import Ctx
from .models import fit_specs, primary_specs
from .predict import boost_for, part_dir
from .utils import derive_seed, hash_ids, read_json, write_json, write_parquet


# ------------------------------------------------------------------ explained subsets (12.4)
def select_subset(members: pd.DataFrame, priority: dict, cap: int) -> list[str]:
    """members: DataFrame(candidate_id, loss). Include the best; the rest by fixed random priority
    (independent of performance beyond membership and of any explanation)."""
    if len(members) == 0:
        return []
    m = members.sort_values(["loss", "candidate_id"])
    best = m.iloc[0].candidate_id
    if len(m) <= cap:
        return sorted(m.candidate_id)
    rest = sorted((c for c in m.candidate_id if c != best), key=lambda c: (priority[c], c))
    return [best] + rest[: cap - 1]


def build_subsets(outdir: Path, global_df: pd.DataFrame | None, cfg: dict, exp: str, matrix: str, cls: str, r: int, f: int):
    mem = pd.read_parquet(outdir / "membership.parquet")
    sc = pd.read_parquet(outdir / "candidate_scores.parquet")[["candidate_id", "loss"]].drop_duplicates("candidate_id")
    caps = sorted(set(cfg["rashomon"]["cap_sensitivity"]) | {cfg["rashomon"]["explanation_model_cap"]})
    prio = {c: derive_seed(cfg["project"]["seed"], "prio", exp, matrix, r, f, c) for c in sc.candidate_id}
    rows = []
    for regime, d in mem.groupby("regime"):
        for eps, de in d.groupby("epsilon"):
            mm = de[de.member_local].merge(sc, on="candidate_id", suffixes=("_x", ""))
            for cap in caps:
                chosen = set(select_subset(mm[["candidate_id", "loss"]], prio, cap))
                for c in mm.candidate_id:
                    rows.append(dict(candidate_id=c, regime=regime, member_type="local", epsilon=eps, cap=cap,
                                     explained=c in chosen, priority=prio[c], n_members=len(mm), n_explained=len(chosen)))
    if global_df is not None and regime_exists(mem, "full"):
        g = global_df[(global_df.model_class == cls) & global_df.member_global]
        for eps, de in g.groupby("epsilon"):
            mm = de.merge(sc, on="candidate_id")
            for cap in caps:
                chosen = set(select_subset(mm[["candidate_id", "loss"]], prio, cap))
                for c in mm.candidate_id:
                    rows.append(dict(candidate_id=c, regime="full", member_type="global", epsilon=eps, cap=cap,
                                     explained=c in chosen, priority=prio[c], n_members=len(mm), n_explained=len(chosen)))
    return pd.DataFrame(rows)


def regime_exists(mem, regime):
    return (mem.regime == regime).any()


# ------------------------------------------------------------------ permutation importance (12.2/12.3)
def permutation_bank(master, exp, matrix, r, f, level, R, n):
    rng = np.random.default_rng(derive_seed(master, "perm", exp, matrix, r, f, level))
    return np.stack([rng.permutation(n) for _ in range(R)])


def grouped_permutation(models: dict, Xt: np.ndarray, yt: np.ndarray, groups: dict, perm: np.ndarray):
    """Joint, same-row-permutation of all columns of a group; frozen models; MAE increase vs unpermuted.

    Returns (delta_pp [M,G,n] mean over repeats, sd [M,G] across repeats of mean-over-participants delta, base_ae [M,n])."""
    ids = list(models)
    R, n = perm.shape
    base_pred = {m: models[m].predict(Xt) for m in ids}
    base_ae = np.stack([np.abs(yt - base_pred[m]) for m in ids])
    G = list(groups)
    delta_pp = np.zeros((len(ids), len(G), n), dtype=np.float32)
    sd = np.zeros((len(ids), len(G)))
    for gi, g in enumerate(G):
        cols = np.asarray(groups[g])
        Xs = np.tile(Xt, (R, 1))
        for k in range(R):
            Xs[k * n:(k + 1) * n][:, cols] = Xt[perm[k]][:, cols]
        for mi, m in enumerate(ids):
            ae = np.abs(np.tile(yt, R) - models[m].predict(Xs)).reshape(R, n)
            d = ae - base_ae[mi][None, :]
            delta_pp[mi, gi] = d.mean(0)
            sd[mi, gi] = d.mean(1).std(ddof=1) if R > 1 else 0.0
    return delta_pp, sd, base_ae


# ------------------------------------------------------------------ partition driver
def explain_partition(ctx: Ctx, matrix: str, cls: str, r: int, f: int, y: np.ndarray, man: dict, outdir: Path, exp: str,
                      run_id: str, global_df: pd.DataFrame | None, variant: str = "standard", save_models: bool = True) -> dict:
    outdir = Path(outdir)
    if (outdir / "importances.parquet").exists():
        return read_json(outdir / "explain_info.json")
    cfg = ctx.cfg
    part = man["repeats"][r][f]
    train, test = np.asarray(part["train"]), np.asarray(part["test"])
    X, names, cmask = ctx.matrix(matrix)
    subsets = build_subsets(outdir, global_df, cfg, exp, matrix, cls, r, f)
    write_parquet(subsets, outdir / "explanation_subset.parquet")
    explained = sorted(set(subsets[subsets.explained].candidate_id))
    specs = {}
    for line in (outdir / "candidate_library.jsonl").read_text().splitlines():
        sp = json.loads(line)
        specs[sp["id"]] = sp
    todo = [specs[c] for c in explained]
    models = fit_specs(todo, X[train], y[train], cfg, f"{exp}|{matrix}|{cls}|r{r}|f{f}|outer", cmask, boost_for(ctx, matrix))
    failed = {k: repr(v) for k, v in models.items() if isinstance(v, Exception)}
    models = {k: v for k, v in models.items() if not isinstance(v, Exception)}
    # supplementary: the primary predictive ensemble, explained separately (never merged into set statistics)
    sel_file = outdir / "selected.json"  # predict + rashomon + explain share one partition directory
    if cls == "mlp" and sel_file.exists():
        sel = read_json(sel_file)["selected"]
        ps = {s["id"]: s for s in primary_specs("mlp", cfg, ctx.master)}
        if sel in ps:
            m = fit_specs([ps[sel]], X[train], y[train], cfg, f"{exp}|{matrix}|{cls}|r{r}|f{f}|outer", cmask, boost_for(ctx, matrix))[sel]
            if not isinstance(m, Exception):
                models["PRIMARY_ENSEMBLE"] = m
    if save_models:
        joblib.dump({k: v for k, v in models.items()}, outdir / "refit_models.joblib", compress=3)
    Xt, yt = X[test], y[test]
    mean_base_mae = float(np.mean(np.abs(yt - y[train].mean())))
    R = cfg["explanations"]["permutation_repeats"]
    arrays = {"models": np.array(list(models)), "test_pos": test, "y_test": yt}
    rows = []
    subset_id = hash_ids(explained)
    for level in ctx.levels(matrix):
        groups = ctx.groups(matrix, level)
        perm = permutation_bank(ctx.master, exp, matrix, r, f, level, R, len(test))
        dpp, sd, base_ae = grouped_permutation(models, Xt, yt, groups, perm)
        arrays[f"{level}__delta_pp"] = dpp
        arrays[f"{level}__sd"] = sd
        arrays[f"{level}__groups"] = np.array(list(groups))
        arrays["base_ae"] = base_ae
        mean_imp = dpp.mean(axis=2)
        for mi, m in enumerate(models):
            for gi, g in enumerate(groups):
                rows.append((m, level, g, float(mean_imp[mi, gi]), float(sd[mi, gi]), float(sd[mi, gi] / np.sqrt(R)),
                             float(base_ae[mi].mean())))
    imp = pd.DataFrame(rows, columns=["candidate_id", "explanation_level", "group_id", "importance_mean", "permutation_sd",
                                      "permutation_se", "model_test_mae"])
    imp.insert(0, "run_id", run_id); imp.insert(1, "variant", variant); imp.insert(2, "feature_matrix", matrix)
    imp.insert(3, "model_class", cls); imp.insert(4, "repeat", r); imp.insert(5, "outer_fold", f)
    imp["method"] = "grouped_permutation_mae_increase"
    imp["mean_baseline_test_mae"] = mean_base_mae
    imp["evaluated_participant_count"] = len(test)
    imp["explained_subset_id"] = subset_id
    # native explanations (own scale; never overlaid across classes)
    nat, rules = [], []
    for m, mod in models.items():
        tab = mod.native_table(names) if hasattr(mod, "native_table") else None
        if tab is None:
            continue
        nat.append(pd.DataFrame(dict(candidate_id=m, **tab)))
        if mod.kind == "tree":
            rules.append(dict(candidate_id=m, n_leaves=mod.info.get("n_leaves"), rules=mod.tree_rules(names)))
    if nat:
        write_parquet(pd.concat(nat), outdir / "native.parquet")
    if rules:
        (outdir / "tree_rules.jsonl").write_text("\n".join(json.dumps(r) for r in rules) + "\n")
    np.savez_compressed(outdir / "participant_loss.npz", **arrays)
    write_parquet(imp, outdir / "importances.parquet")
    info = dict(n_explained=len(models), n_failed_refit=len(failed), failed=failed, mean_baseline_test_mae=mean_base_mae,
                subset_id=subset_id, permutation_repeats=R)
    write_json(outdir / "explain_info.json", info)
    return info
