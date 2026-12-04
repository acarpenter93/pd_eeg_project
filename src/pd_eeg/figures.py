"""Figures (vector PDF/SVG + 300-dpi PNG) with exported figure data (guide section 19). Missing inputs are skipped and logged."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import metadata_dir, profile
from .utils import write_json

COL = {"elastic_net": "#1b6ca8", "tree": "#c46a00", "mlp": "#2a8a4a"}
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


class Fig:
    def __init__(self, outdir: Path, synthetic: bool):
        self.dir = Path(outdir); self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "data").mkdir(exist_ok=True)
        self.synth = synthetic; self.status = {}

    def save(self, name, fig, data: pd.DataFrame):
        if self.synth:
            fig.text(0.5, 0.995, "SYNTHETIC DATA - software verification only", ha="center", va="top", color="#b00020", fontsize=8, weight="bold")
        for ext in ("pdf", "svg"):
            fig.savefig(self.dir / f"{name}.{ext}", bbox_inches="tight")
        fig.savefig(self.dir / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        data.to_csv(self.dir / "data" / f"{name}.csv", index=False)
        self.status[name] = "done"


def _read(rd, name, tsv=False):
    p = Path(rd) / name
    if not p.exists():
        return None
    return pd.read_csv(p, sep="\t") if tsv else pd.read_parquet(p)


def make_all_figures(cfg, ctx, man, rd) -> int:
    rd = Path(rd)
    F = Fig(Path("figures") / rd.name, profile(cfg) == "synthetic_smoke")
    prim = lambda d: d[(d.regime == "full") & (d.member_type == "local") & (d.epsilon == cfg["rashomon"]["epsilon_main"])
                       & (d.cap == cfg["rashomon"]["explanation_model_cap"])]

    def run(name, fn):
        try:
            res = fn()
            if res is None:
                F.status[name] = "skipped: inputs missing"
        except Exception as e:  # a failed figure never silently disappears
            F.status[name] = f"FAILED: {type(e).__name__}: {e}"
            plt.close("all")

    # 1 cohort flow
    def f1():
        md = metadata_dir(cfg)
        a = pd.read_csv(md / "participants_audit.tsv", sep="\t")
        qc = md / "recordings_qc_standard.tsv"
        rows = [("inventoried", len(a)), ("PD", int((a.exclusion_reason != "not_PD").sum())),
                ("rest recording + concurrent valid target", int(a.included.astype(bool).sum()))]
        if qc.exists():
            q = pd.read_csv(qc, sep="\t")
            rows.append(("passed QC (final N)", int(q.failure.isna().sum())))
        d = pd.DataFrame(rows, columns=["stage", "n"])
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.barh(d.stage[::-1], d.n[::-1], color="#6b8fb5"); [ax.text(v, i, f" {v}", va="center") for i, v in enumerate(d.n[::-1])]
        ax.set_xlabel("participants"); F.save("fig1_cohort_flow", fig, d); return d
    run("fig1", f1)

    M = _read(rd, "metrics_summary_core.tsv", True)
    # 2 prediction
    def f2():
        if M is None: return None
        d = M.copy(); d["label"] = d.feature_matrix + "/" + d.model_class
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(d) + 1.6))
        y = np.arange(len(d))
        ax.errorbar(d.MAE, y, xerr=[d.MAE - d.MAE_ci_low, d.MAE_ci_high - d.MAE], fmt="o", color="k", ecolor="gray", capsize=2)
        ax.set_yticks(y); ax.set_yticklabels(d.label)
        mb = d.MAE_mean_baseline.iloc[0]; md_ = d.MAE_median_baseline.iloc[0]
        ax.axvline(mb, color="#b00020", ls="--", label="train-mean baseline"); ax.axvline(md_, color="#555", ls=":", label="train-median baseline")
        ax.set_xlabel("repeated-CV MAE (score units); 95% participant-bootstrap CI (conditional)"); ax.legend(frameon=False)
        F.save("fig2_prediction", fig, d); return d
    run("fig2", f2)
    # 3 predicted vs observed
    def f3():
        P = _read(rd, "predictions_core.parquet")
        if P is None: return None
        d = P[(P.feature_matrix == "channel") & (P.model_class == "elastic_net")].groupby("participant_id")[["y_true", "y_pred"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(3.6, 3.6)); ax.scatter(d.y_true, d.y_pred, s=14, color=COL["elastic_net"])
        lim = [min(d.y_true.min(), d.y_pred.min()), max(d.y_true.max(), d.y_pred.max())]; ax.plot(lim, lim, "k:")
        ax.set_xlabel("observed score"); ax.set_ylabel("predicted (repeat-averaged cross-fitted)"); ax.set_title("channel / Elastic Net", fontsize=9)
        F.save("fig3_pred_vs_obs", fig, d); return d
    run("fig3", f3)
    # 4 acceptance vs epsilon
    def f4():
        R = _read(rd, "rashomon_summary_core.parquet")
        if R is None: return None
        d = R[(R.regime == "full")].groupby(["feature_matrix", "model_class", "epsilon"]).agg(
            frac=("accept_frac_attempted", "median"), retained=("retained", "median"), attempted=("attempted", "median")).reset_index()
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        for c, g in d.groupby("model_class"):
            for m, gg in g.groupby("feature_matrix"):
                ax[0].plot(gg.epsilon, gg.frac, "-o", color=COL[c], alpha=.4 + .2 * ["channel", "region", "band"].index(m), label=f"{c}/{m}")
                ax[1].plot(gg.epsilon, gg.retained, "-o", color=COL[c], alpha=.4 + .2 * ["channel", "region", "band"].index(m))
        ax[0].set_ylabel("accepted / attempted (median over partitions)"); ax[1].set_ylabel("retained recipes (count)")
        for a in ax: a.set_xlabel("epsilon")
        ax[0].legend(frameon=False, fontsize=6); F.save("fig4_acceptance_vs_epsilon", fig, d); return d
    run("fig4", f4)
    S = _read(rd, "stability_core.parquet")
    # 5 importance heatmap (fixed rule: repeat 0 / fold 0)
    def f5():
        from .predict import part_dir
        p = part_dir(rd, "core", "channel", "elastic_net", 0, 0) / "importances.parquet"
        if not p.exists(): return None
        I = pd.read_parquet(p); I = I[(I.explanation_level == "channel") & (I.candidate_id != "PRIMARY_ENSEMBLE")]
        piv = I.pivot(index="candidate_id", columns="group_id", values="importance_mean")
        fig, ax = plt.subplots(figsize=(7, 4)); v = np.nanmax(np.abs(piv.to_numpy())) or 1
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=90, fontsize=6); ax.set_ylabel("candidate models")
        plt.colorbar(im, label="MAE increase on permutation (score units)"); ax.set_title("channel level, EN, repeat 0 fold 0", fontsize=9)
        F.save("fig5_importance_heatmap", fig, piv.reset_index()); return piv
    run("fig5", f5)
    # 6 importance ranges
    def f6():
        C = _read(rd, "feature_categories_core.tsv", True)
        if C is None: return None
        d = C[(C.regime == "full") & (C.member_type == "local") & (C.epsilon == cfg["rashomon"]["epsilon_main"]) & (C.level == "band")]
        g = d.groupby(["feature_matrix", "model_class", "group_id"])[["min", "median", "max"]].median().reset_index()
        g = g[g.feature_matrix == "channel"]
        fig, ax = plt.subplots(figsize=(6, 3))
        for i, (c, gg) in enumerate(g.groupby("model_class")):
            x = np.arange(len(gg)) + i * 0.25
            ax.vlines(x, gg["min"], gg["max"], color=COL[c], lw=3, alpha=.5, label=c); ax.plot(x, gg["median"], "k_", ms=8)
        ax.set_xticks(np.arange(len(gg)) + .25); ax.set_xticklabels(gg.group_id, rotation=45); ax.axhline(0, color="gray", lw=.5)
        ax.set_ylabel("grouped-permutation importance\n(min-max, median)"); ax.legend(frameon=False)
        F.save("fig6_importance_ranges", fig, g); return g
    run("fig6", f6)
    # 7 H3 grouping with shuffled-label reference
    def f7():
        if S is None: return None
        d = prim(S[(S.feature_matrix == "channel")])
        N = _read(rd, "explanation_null_comparison.tsv", True)
        fig, ax = plt.subplots(figsize=(6, 3.2)); lv = ["channel", "region", "band"]
        for i, c in enumerate(sorted(d.model_class.unique())):
            data = [d[(d.model_class == c) & (d.level == l)].J_adj.dropna().to_numpy() for l in lv]
            ax.boxplot(data, positions=np.arange(3) + i * .25, widths=.2, patch_artist=True, boxprops=dict(facecolor=COL[c], alpha=.5))
        if N is not None and len(N):
            n = N[N.metric == "J_adj"]
            for _, r in n.iterrows():
                x = lv.index(r.level) if r.level in lv else None
                if x is not None and np.isfinite(r.null_q05):
                    ax.fill_between([x - .15, x + .35], r.null_q05, r.null_q95, color="gray", alpha=.25)
        ax.set_xticks(np.arange(3) + .1); ax.set_xticklabels(lv); ax.set_ylabel("chance-adjusted top-k Jaccard"); ax.set_xlabel("explanation level (same channel-trained models)")
        F.save("fig7_h3_grouping", fig, d[["model_class", "level", "repeat", "outer_fold", "J_adj", "J_obs", "spearman_mean", "range_width_norm_median", "d", "k"]]); return d
    run("fig7", f7)
    # 8 H4
    def f8():
        H = _read(rd, "h4_coverage_core.parquet")
        if H is None or "median_coverage" not in H: return None
        d = H[(H.interval == "minmax") & H.evaluable.astype(bool)]
        if d.empty: return None
        fig, ax = plt.subplots(1, 2, figsize=(7, 3))
        for l, g in d.groupby("level"):
            ax[0].hist(g.median_coverage, alpha=.5, label=l); ax[1].hist(g.frac_all_containment, alpha=.5)
        ax[0].set_xlabel("median coordinate coverage"); ax[1].set_xlabel("fraction all-coordinate containment"); ax[0].legend(frameon=False)
        F.save("fig8_h4_compatibility", fig, d); return d
    run("fig8", f8)
    # 9 robustness
    def f9():
        if S is None: return None
        d = S[(S.regime == "full") & (S.member_type == "local") & (S.feature_matrix == "channel") & (S.cap == cfg["rashomon"]["explanation_model_cap"])]
        g = d.groupby(["model_class", "level", "epsilon"]).J_adj.median().reset_index()
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        for (c, l), gg in g.groupby(["model_class", "level"]):
            ax[0].plot(gg.epsilon, gg.J_adj, "-o", color=COL[c], alpha={"channel": .4, "region": .7, "band": 1}[l], label=f"{c}/{l}")
        ax[0].set_xlabel("epsilon"); ax[0].set_ylabel("median adjusted Jaccard"); ax[0].legend(frameon=False, fontsize=6)
        cap = prim(S[(S.feature_matrix == "channel")]) if False else S[(S.regime == "full") & (S.member_type == "local") & (S.feature_matrix == "channel") & (S.epsilon == cfg["rashomon"]["epsilon_main"])]
        gc = cap.groupby(["model_class", "level", "cap"]).J_adj.median().reset_index()
        for (c, l), gg in gc.groupby(["model_class", "level"]):
            ax[1].plot(gg.cap, gg.J_adj, "-o", color=COL[c], alpha={"channel": .4, "region": .7, "band": 1}[l])
        ax[1].set_xlabel("explained-model cap"); F.save("fig9_robustness", fig, pd.concat([g.assign(panel="epsilon"), gc.assign(panel="cap")])); return g
    run("fig9", f9)
    # 10 OPTIONAL extension: constrained vs unrestricted accuracy and biomarker importance stability
    def f10():
        perf, stab = _read(rd, "optional_feature_set_performance.tsv", True), _read(rd, "optional_biomarker_stability.tsv", True)
        if perf is None or stab is None:
            return None
        D = _read(rd, "optional_D_constrained_vs_unrestricted.tsv", True)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].bar(perf.feature_set, perf.MAE, color="#6b8fb5")
        ax[0].set_ylabel("repeated-CV MAE (score units)"); ax[0].tick_params(axis="x", rotation=30)
        if D is not None and len(D) and "ci_low" in D:
            ax[0].set_title(f"D = MAE_constrained - MAE_unrestricted: {D.mean_diff.iloc[0]:.2f} "
                            f"[{D.ci_low.iloc[0]:.2f}, {D.ci_high.iloc[0]:.2f}]", fontsize=7)
        s = stab[stab.feature_matrix == "constrained"] if "constrained" in set(stab.feature_matrix) else stab
        x = np.arange(len(s))
        ax[1].vlines(x, s["min"], s["max"], color="#1b6ca8", lw=3, alpha=.5); ax[1].plot(x, s["median"], "k_", ms=10)
        ax[1].set_xticks(x); ax[1].set_xticklabels(s.group_id, rotation=30, fontsize=7); ax[1].axhline(0, color="gray", lw=.5)
        ax[1].set_ylabel("biomarker permutation importance\n(min-max over explained models, median)")
        F.save("fig10_optional_constrained_vs_unrestricted", fig, pd.concat([perf.assign(panel="accuracy"), stab.assign(panel="stability")]))
        return perf
    run("fig10", f10)

    # S1 supplementary: the primary 5-seed MLP ensemble's own grouped importance (not a Rashomon-set statistic)
    def fs1():
        E = _read(rd, "primary_ensemble_importance_core.tsv", True)
        if E is None or E.empty:
            return None
        d = E[(E.feature_matrix == "channel") & (E.explanation_level.isin(["region", "band"]))]
        if d.empty:
            return None
        fig, ax = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        for a, lv in zip(ax, ["band", "region"]):
            g = d[d.explanation_level == lv]
            groups = sorted(g.group_id.unique())
            a.boxplot([g[g.group_id == x].importance_mean.to_numpy() for x in groups], patch_artist=True,
                      boxprops=dict(facecolor=COL["mlp"], alpha=.5))
            a.set_xticks(range(1, len(groups) + 1)); a.set_xticklabels(groups, rotation=30, fontsize=7)
            a.axhline(0, color="gray", lw=.5); a.set_title(f"{lv} level", fontsize=8)
        ax[0].set_ylabel("grouped-permutation importance\n(MAE increase, score units)")
        fig.suptitle("Supplementary: primary MLP ensemble (channel-trained), distribution over outer partitions", fontsize=8, y=1.02)
        F.save("figS1_primary_mlp_ensemble", fig, d); return d
    run("figS1", fs1)
    (Path(F.dir) / "figure_status.json").write_text(__import__("json").dumps(F.status, indent=2))
    return sum(v == "done" for v in F.status.values())
