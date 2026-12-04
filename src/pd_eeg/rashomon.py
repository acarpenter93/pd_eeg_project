"""Sampled, cross-validation-screened Rashomon sets (guide section 11).

Memberships are determined ONLY from inner-CV losses on outer-training participants. Outer test labels are never used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .context import Ctx
from .models import boot_specs, complexity_key, extended_specs, structural_key
from .predict import inner_mean_baseline_mae, part_dir, pooled_mae, score_specs, val_concat
from .utils import hash_array, hash_ids, read_json, write_json, write_parquet, derive_seed

TOL = 1e-12


def membership_flags(L: np.ndarray, L_ref: float, eps: float) -> np.ndarray:
    """member(j, eps) = finite(L_j) and L_j <= (1+eps)*L_ref + 1e-12 (nested in eps by construction)."""
    L = np.asarray(L, float)
    return np.isfinite(L) & (L <= (1.0 + eps) * L_ref + TOL)


def rank_structural(specs, L):
    """Best candidate per structural setting, ordered by (loss, complexity, id)."""
    best = {}
    for s in specs:
        l = L.get(s["id"], np.nan)
        if not np.isfinite(l):
            continue
        k = structural_key(s)
        cur = best.get(k)
        key = (l, complexity_key(s), s["id"])
        if cur is None or key < cur[0]:
            best[k] = (key, s)
    return [v[1] for v in sorted(best.values(), key=lambda t: t[0])]


def _table(specs, L, err, oof, matrix, r, f):
    rows = []
    for s in specs:
        ok = s["id"] in oof
        rows.append(dict(candidate_id=s["id"], regime=s["regime"], model_class=s["cls"], feature_matrix=matrix, repeat=r,
                         outer_fold=f, loss=L.get(s["id"], np.nan) if ok else np.nan, success=bool(ok and np.isfinite(L.get(s["id"], np.nan))),
                         error=err.get(s["id"]), structural_key=structural_key(s), boot=s["boot"],
                         oof_hash_1e6=hash_array(oof[s["id"]], 6) if ok else None))
    return pd.DataFrame(rows)


def screen_partition(ctx: Ctx, matrix: str, cls: str, r: int, f: int, y: np.ndarray, man: dict, outdir: Path, exp: str,
                     mode: str = "main", main_dir: Path | None = None) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "membership.parquet").exists():
        return read_json(outdir / "signal.json")
    cfg = ctx.cfg
    eps_list = cfg["rashomon"]["epsilon_sweep"]
    part = man["repeats"][r][f]
    train, inner = np.asarray(part["train"]), part["inner"]
    yv = y[val_concat(inner)]
    tag = f"{exp}|{matrix}|{cls}|r{r}|f{f}"
    cache = outdir / "score_cache.pkl"
    tables, mem_rows, all_specs = [], [], []
    info = dict(matrix=matrix, cls=cls, repeat=r, outer_fold=f, mode=mode)
    if mode == "main":
        full = extended_specs(cls, cfg, ctx.master)
        oof, err = score_specs(ctx, full, matrix, y, train, inner, cache, tag)
        L = pooled_mae(oof, yv)
        ok_L = np.array([L.get(s["id"], np.nan) for s in full])
        if not np.isfinite(ok_L).any():
            raise RuntimeError(f"all candidates failed for {tag}")
        L_star = float(np.nanmin(ok_L))
        tables.append(_table(full, L, err, oof, matrix, r, f))
        all_specs += full
        for eps in eps_list:
            fl = membership_flags(ok_L, L_star, eps)
            for s, m, l in zip(full, fl, ok_L):
                mem_rows.append(dict(candidate_id=s["id"], regime="full", epsilon=eps, member_local=bool(m), ref_loss=L_star, loss=l))
        distinct = {}
        for e in eps_list:
            fl = membership_flags(ok_L, L_star, e)
            distinct[str(e)] = int(len({hash_array(oof[s["id"]], 6) for s, m in zip(full, fl) if m and s["id"] in oof}))
        info.update(L_star_full=L_star, n_attempted_full=len(full), n_success_full=int(np.isfinite(ok_L).sum()),
                    n_distinct_oof_full=distinct)
        top = rank_structural(full, L)[: cfg["library"]["boot_top_settings"]]
        bspecs = boot_specs(cls, top, cfg["library"]["boot_recipes_primary"], ctx.master, "boot")
        regime_ref = [("boot", bspecs, L_star)]
    else:  # bootstrap_refits sensitivity (guide 11.5): best structural setting x B recipes, kept separate
        sc = pd.read_parquet(Path(main_dir) / "candidate_scores.parquet")
        sc = sc[(sc.regime == "full") & sc.success]
        sig = read_json(Path(main_dir) / "signal.json")
        L_star = float(sig["L_star_full"])
        extended = extended_specs(cls, cfg, ctx.master)
        Lm = dict(zip(sc.candidate_id, sc.loss))
        top = rank_structural(extended, Lm)[:1]
        bspecs = boot_specs(cls, top, cfg["rashomon"]["bootstrap_refits"], ctx.master, "sens_boot")
        regime_ref = [("sens_boot", bspecs, L_star)]
        info.update(L_star_full=L_star)
    for regime, specs, L_full_ref in regime_ref:
        oofb, errb = score_specs(ctx, specs, matrix, y, train, inner, cache, tag)
        Lb = pooled_mae(oofb, yv)
        arr = np.array([Lb.get(s["id"], np.nan) for s in specs])
        tables.append(_table(specs, Lb, errb, oofb, matrix, r, f))
        all_specs += specs
        if np.isfinite(arr).any():
            Lb_star = float(np.nanmin(arr))
            for eps in eps_list:
                fl = membership_flags(arr, Lb_star, eps)         # bias-matched reference (bootstrap penalty removed)
                fl_full = membership_flags(arr, L_full_ref, eps)  # vs original L*: reported for transparency
                for s, m, m2, l in zip(specs, fl, fl_full, arr):
                    mem_rows.append(dict(candidate_id=s["id"], regime=regime, epsilon=eps, member_local=bool(m),
                                         member_vs_full_ref=bool(m2), ref_loss=Lb_star, loss=l))
            info[f"L_star_{regime}"] = Lb_star
        info[f"n_attempted_{regime}"] = len(specs)
        info[f"n_success_{regime}"] = int(np.isfinite(arr).sum())
    base = inner_mean_baseline_mae(y, inner)
    info["inner_mean_baseline_mae"] = base
    info["inner_skill"] = float(1 - info["L_star_full"] / base) if base > 0 else None
    gate = cfg["rashomon"]["weak_signal_min_skill"]
    info["null_like"] = bool(info["inner_skill"] is None or info["inner_skill"] < gate)
    import json as _json
    (outdir / "candidate_library.jsonl").write_text("\n".join(_json.dumps(sp, default=str) for sp in all_specs))
    sct = pd.concat(tables)
    write_parquet(sct, outdir / "candidate_scores.parquet")
    mem = pd.DataFrame(mem_rows)
    if "member_vs_full_ref" not in mem:
        mem["member_vs_full_ref"] = mem["member_local"]
    else:
        mem["member_vs_full_ref"] = mem["member_vs_full_ref"].fillna(mem["member_local"]).astype(bool)
    mem.insert(0, "feature_matrix", matrix); mem.insert(1, "model_class", cls); mem["repeat"] = r; mem["outer_fold"] = f
    write_parquet(mem, outdir / "membership.parquet")
    write_json(outdir / "signal.json", info)
    return info


def global_membership(run_dir, exp: str, matrix: str, r: int, f: int, classes: list[str], eps_list: list[float]) -> pd.DataFrame:
    """Common-loss subset: L_global = min over the union of the extended (full-regime) libraries (guide 11.3)."""
    gdir = part_dir(run_dir, exp, matrix, "GLOBAL", r, f)
    outf = gdir / "membership_global.parquet"
    if outf.exists():
        return pd.read_parquet(outf)
    frames = []
    for c in classes:
        p = part_dir(run_dir, exp, matrix, c, r, f) / "candidate_scores.parquet"
        if not p.exists():
            raise FileNotFoundError(f"class {c} screening missing for {matrix} r{r} f{f}: run `rashomon` first")
        d = pd.read_parquet(p)
        frames.append(d[d.regime == "full"])
    allc = pd.concat(frames)
    ok = allc[allc.success]
    L_global = float(ok.loss.min())
    rows = []
    for eps in eps_list:
        fl = membership_flags(allc.loss.to_numpy(), L_global, eps)
        rows.append(pd.DataFrame(dict(candidate_id=allc.candidate_id.values, model_class=allc.model_class.values, epsilon=eps,
                                      member_global=fl, ref_loss_global=L_global, feature_matrix=matrix, repeat=r, outer_fold=f)))
    out = pd.concat(rows)
    write_parquet(out, outf)
    return out
